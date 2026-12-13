# ModelSeek (`msd` + `msc`) — System Design Document

## 1. Executive Summary & Mission

**ModelSeek** is a local empirical qualification and benchmarking system for agentic coding LLMs. Given a user-supplied list of candidate models, ModelSeek automatically probes the host hardware, sweeps model/quantization/hardware/runtime configurations through a real coding agent harness (**OpenCode**), grades every attempt independently against hidden acceptance tests, and ranks configurations to answer one practical question:

> **For this specific machine, which combination of model, quantization, accelerator, inference engine, and runtime settings delivers the best coding engineer?**

### Core Design Tenets
1. **Empirical over theoretical**: No reliance on parameter counts, TOPS, or published leaderboards; every configuration is measured end-to-end executing real coding tasks via OpenCode.
2. **Accuracy first, speed second (with productivity visibility)**: Primary ranking is gated by basic agent functionality (L1) and ordered by difficulty-weighted correctness across multi-level coding tasks, breaking ties and comparing trade-offs via throughput (`tok/s`), productivity (`weighted tasks/hr`), and the Pareto frontier.
3. **Live "Hopper" UX**: The user discovers candidate models asynchronously (e.g., via external research or AI search) and throws them into `msd`'s live queue via `msc add` *while `msd` is actively running*. `msd` resolves, schedules, and fast-fail qualifies newcomers without disrupting active measurements.
4. **Minimum wall-clock time to best model**: Default execution uses **staged progressive elimination** with fail-fast L1 early-abort (with an explicit `--brute-force` override for exhaustive sweeps or quantization-cliff studies).
5. **Strict serial execution (MVP)**: Exactly one inference container and one active agent/evaluator run execute at any instant. This avoids holistic multi-model VRAM/RAM contention management and guarantees uncontaminated performance and energy telemetry.
6. **Zero-`sudo` Linux operation**: Runs entirely as an unprivileged user belonging to the `docker` group on Ubuntu Linux LTS. No `apt-get` mutations, no root daemon, no host credential leakage into agent sandboxes.

### Target Host Classes (Supported Hardware)
ModelSeek is hardware-agnostic, designed for modern Linux x86_64 workstations with any combination of CPU, discrete GPU, integrated GPU, and NPU:

| Subsystem | Example Workstation Hardware | Linux Device / Runtime | Notes |
| --- | --- | --- | --- |
| **CPU** | Multi-core x86_64 CPU (e.g., 16–32 cores) | Host CPU / cgroups + Intel/AMD RAPL (`/sys/class/powercap/intel-rapl:0`) | System RAM (e.g., 64 GiB) |
| **dGPU (`gpu:nvidia`)** | NVIDIA discrete GPU (e.g., 24–32 GiB VRAM) | Docker `nvidia` runtime (`--gpus`) + NVML | Primary high-speed CUDA accelerator |
| **iGPU (`gpu:intel`)** | Intel Integrated Graphics | `/dev/dri/renderD*` (Mesa Vulkan / SYCL / OpenVINO) | Shares unified system RAM |
| **NPU (`npu:intel`)** | Intel Integrated NPU | `/dev/accel/accel0` (`root:render`) | OpenVINO NPU plugin (Phase 2a) |
| **Storage** | Separate `/` root and `/home` data partitions | Bind-mounted host directories under `~/.local/share/modelseek` | **Critical constraint**: never bake weights into Docker images or `/var/lib/docker` |

---

## 2. Key Architectural Decisions & Tradeoffs

### 2.1 MVP Inference Backend Selection: Why `llama.cpp` (`llama-server`)

MVP requires **`cpu` + `gpu:nvidia` (CUDA) + `gpu:intel` (Vulkan iGPU)** to all execute out of the box with a single clean backend implementation before adding secondary engines.

| Backend | `cpu` | `gpu:nvidia` (CUDA) | `gpu:intel` (iGPU) | `npu:intel` | Artifact Format | OpenAI API + Fine-Grained Telemetry |
| --- | --- | --- | --- | --- | --- | --- |
| **`llama.cpp` (`llama-server`)** | **Native (AVX2/VNNI, mmap)** | **Native (CUDA / FlashAttn)** | **Native (Vulkan / SYCL)** | No | GGUF (`Q2`..`Q8`, `F16`) | Native `/v1/chat/completions`, `--jinja` tool parser, `/metrics`, per-request `timings` |
| `vllm` | Experimental / slow | Native (CUDA, FP8, NVFP4, AWQ) | Poor / unsupported on Intel iGPU | No | HF Safetensors / FP8 / NVFP4 / AWQ | Native OpenAI API + Prometheus `/metrics` |
| `ollama` | Via `llama.cpp` | Via `llama.cpp` | No mainline Intel iGPU (requires fork) | No | Proprietary blob store | Wraps `llama.cpp`; hides KV/template/thread controls |
| `openvino` (OVMS / GenAI) | Supported | No | Native (OpenVINO GPU) | **Native (NPU)** | OpenVINO IR (`INT4`/`INT8`/`FP16`) | OpenAI-compatible via OVMS |

**Derivation**:
- **`llama.cpp` (`llama-server`) is the only single inference engine that natively spans `cpu`, `gpu:nvidia`, and `gpu:intel` using one uniform model format (GGUF)**, enabling true apples-to-apples hardware comparison on identical weight files across all three MVP accelerators.
- `msd` defines a clean **`BackendAdapter` trait** so additional engines plug in cleanly without changing the scheduler, proxy, sandbox, or database:
  - **Phase 1 (MVP)**: `LlamaCppAdapter` (`cpu`, `gpu:nvidia` CUDA, `gpu:intel` Vulkan).
  - **Phase 2a (NPU Unlock)**: `OpenVinoAdapter` (`npu:intel` via `/dev/accel/accel0` + `gpu:intel` OpenVINO).
  - **Phase 2b (CUDA FP8/NVFP4 Unlock)**: `VllmAdapter` (`gpu:nvidia` for direct HF safetensors, FP8, NVFP4, AWQ, GPTQ comparison against `llama.cpp` CUDA).
  - **Phase 2c (Ecosystem)**: `OllamaAdapter` (optional Modelfile/tag comparison).

### 2.2 Container Isolation & Zero-`sudo` Security Model

Running untrusted, hallucination-prone coding agents with shell execution tools directly on a developer's host is unsafe and scientifically uncontrolled. ModelSeek uses Docker (via the Rust `bollard` crate over `/var/run/docker.sock`, requiring only `docker` group membership—**zero `sudo`**) with a **3-container boundary**:

1. **Inference Container** (reused across tasks within a single configuration tuple to amortize model load/compile time): runs `llama-server` (or Phase 2 engine) with only the targeted accelerator passed through and read-only bind-mount of the model cache directory.
2. **Agent Sandbox Container** (ephemeral, recreated fresh per `(config, task, repeat)`): runs OpenCode against a clean copy of the task repository. Contains zero host `$HOME` mounts, zero SSH keys, zero API keys, and **no internet access**—network egress is restricted exclusively to `msd`'s local OpenAI telemetry proxy.
3. **Independent Evaluator Container** (ephemeral, recreated fresh per attempt): starts from a fresh copy of the base repository, applies **only** the `git diff` patch produced by the agent sandbox, mounts `hidden/` tests read-only, compiles, and executes `evaluate.sh`. The agent can never read, infer, or tamper with hidden tests.

### 2.3 OpenCode Distribution & Pinning

Inspected on host, `opencode` (v2.1.2) is a **self-contained dynamically linked x86_64 ELF binary** depending only on standard `libc.so.6`, `libpthread`, `libdl`, and `libm`.

- **Acquisition (no `sudo`, no `apt-get`)**: `msd` downloads a pinned official OpenCode release archive from GitHub Releases, verifies its SHA-256 checksum, and stores the binary at `~/.local/share/modelseek/tools/opencode-<version>/opencode`. (Alternatively, `--opencode-bin` may reference an existing host binary whose SHA-256 is recorded in the DB.)
- **Injection**: Bind-mounted read-only (`:ro`) at `/usr/local/bin/opencode` inside the slim Agent Sandbox container image, guaranteeing identical OpenCode version across every run in a campaign.
- **Invocation**:
  ```bash
  opencode run \
      --standalone \
      --model modelseek/<config_id> \
      --agent build \
      --format json \
      --auto \
      "$(cat /workspace/.ms_prompt.md)"
  ```
  - `--standalone` isolates the agent from any host OpenCode background service.
  - `--auto` enables non-interactive permission auto-approval within the sandboxed container.
  - `--format json` streams structured JSON events (`events.jsonl`) for tool-call and session analytics.

### 2.4 Pre-Quantized Artifacts (MVP) vs. On-the-Fly Quantization

**MVP uses pre-quantized artifacts exclusively** (pinned by HuggingFace repo ID + commit SHA + filename):
- **Wall-clock efficiency**: Local quantization/calibration of 30B–70B models consumes tens of minutes to hours and high RAM/disk spikes, working directly against minimum time-to-discovery.
- **Reproducibility**: Exact HF commit SHA + file SHA-256 lets results be reproduced or compared directly against community artifacts (`ggml-org`, `bartowski`, `unsloth`, official vendor GGUF/FP8/OV-IR repos).
- **Extensibility**: The `ArtifactResolver` includes a `QuantSource` seam so Phase 2 can optionally run containerized `optimum-cli export openvino` (valuable for Intel NPU where fewer pre-exported IR repos exist) or `llama-quantize`, cached identically by `(base_sha, recipe_hash)`.

### 2.5 Staged Progressive Elimination vs. Brute Force

A naive full factorial sweep (`5 models × 4 quants × 3 devices × 28 tasks × 3 repeats = 5,040 runs`) takes ~35 days serially. ModelSeek defaults to **Staged Progressive Elimination** to minimize wall-clock time to finding the best model, while preserving `--brute-force` for controlled experiments (e.g., full quantization-cliff curves):

- **Stage 0 (Static Feasibility Filter — 0s)**: Reject impossible combinations (estimated weight + KV cache > VRAM/RAM budget, unsupported backend/device/quant pair) and record explicit `skipped:<reason>`.
- **Stage 1 (L1 Agent Smoke Gate — ~2–5 min/config)**: Run the 8 trivial tool/edit/shell tests. **Fail-fast early abort**: if a config fails >1 L1 task (making the >=95% gate mathematically unreachable, or configurable `fail_fast_threshold`), immediately abort remaining L1 tasks and mark `DISQUALIFIED`.
- **Stage 2 (L2 Engineering Screen)**: Run 12 self-contained deterministic programming tasks on Stage 1 survivors. Prune configs falling below configurable margin (e.g., outside top-`K` or >20 weighted points behind live leader).
- **Stage 3 (L3 screen)**: Every config that clears the Stage-2 gate runs each L3 task once, so models are compared side by side on the hard tasks before any is measured in depth.
- **Stage 4 (L3 finals)**: Once no config has L1, L2 or screen work left, finals are decided in one pass over every screened config: the top-`K` by L3 screen score (or within the margin of the best) run the remaining `N-1` repetitions (default `N=3`) to measure reproducibility and establish the champion; the rest complete with their screen result. Screened configs waiting for that decision do not pin their weights (they are re-fetched if they make the finals).

---

## 3. System Architecture & Topology

### 3.1 High-Level Component Diagram

```mermaid
flowchart TB
    User["User / External AI Model Discovery"] -->|"msc add / watch / report"| MSC["msc (Rust CLI)"]
    MSC <-->|"HTTP/JSON + SSE over Unix Socket\n($XDG_RUNTIME_DIR/modelseek/msd.sock)"| IPC["msd IPC Server (axum)"]

    subgraph MSD["msd (Rust Background Daemon, Auto-Spawned, Serial Executor)"]
        IPC --> Hopper["Live Qualification Hopper\n& Priority Scheduler"]
        Hopper --> Resolver["HF Artifact Resolver\n(Metadata async; Pulls between runs)"]
        Hopper --> Prober["Hardware Prober\n(CPU / NVIDIA GPU / Intel iGPU / NPU)"]
        Hopper --> Runner["Serial Execution Engine\n(1 active config, 1 active run)"]
        Runner --> Proxy["In-Process OpenAI Telemetry Proxy\n(axum: TTFT, tok/s, tool-call trace)"]
        Runner --> Sampler["1Hz System Telemetry Sampler\n(/proc, cgroups, NVML, Intel RAPL)"]
        Runner --> DockerCtl["Docker Orchestrator (bollard)"]
        Hopper <--> DB[("SQLite WAL\nmodelseek.db")]
        Runner --> Store["Artifact Store\n(~/.local/share/modelseek/runs/)"]
    end

    subgraph DOCKER["Docker Engine (Zero-Sudo via docker group, --read-only, --user uid:gid)"]
        Inf["Inference Container\n(llama-server: cpu | cuda | vulkan)\nDevices: none | --gpus | /dev/dri"]
        Sand["Agent Sandbox Container (Ephemeral, --network none)\nPinned opencode :ro | Clean Repo | ms-bridge\nEgress: Bind-mounted proxy.sock ONLY"]
        Eval["Independent Evaluator Container (Ephemeral, --network none)\nClean Repo + agent patch.diff + hidden/ :ro"]
    end

    DockerCtl -.->|"lifecycle & stats"| Inf
    DockerCtl -.->|"lifecycle & stats"| Sand
    DockerCtl -.->|"lifecycle & stats"| Eval
    Sand -->|"127.0.0.1 -> ms-bridge -> proxy.sock"| Proxy
    Proxy -->|"Forwarded inference (127.0.0.1:<port>)"| Inf
```

### 3.2 Serial Execution & Live Hopper Sequence

```mermaid
sequenceDiagram
    participant U as User (msc)
    participant D as msd Scheduler
    participant H as HF Hub / Cache
    participant I as Inference Container
    participant P as msd Telemetry Proxy
    participant S as Sandbox (OpenCode)
    participant E as Evaluator Container

    Note over D,I: Active Serial Run (Model A, Q4_K_M, gpu:nvidia)
    D->>I: Start llama-server (if config changed) & wait /health
    D->>S: Launch fresh sandbox (clean repo, proxy-only net)
    S->>P: POST /v1/chat/completions (stream=true)
    P->>I: Forward request + record TTFT / SSE chunk timings
    I-->>P: SSE token stream + timings
    P-->>S: Stream response + log proxy_trace.jsonl

    par Mid-Run Hopper Ingestion (Non-Blocking)
        U->>D: msc add Qwen/Qwen3-Coder-30B-A3B-Instruct
        D->>H: Async metadata-only API query (no weight download!)
        D-->>U: Queued (3 feasible configs, Stage-1-First priority)
    end

    S-->>D: Exit (events.jsonl + extracted patch.diff)
    D->>S: Destroy sandbox container
    D->>E: Launch fresh evaluator (base repo + patch.diff + hidden/ :ro)
    E-->>D: eval_result.json (FAIL_TO_PASS / PASS_TO_PASS)
    D->>E: Destroy evaluator container
    D->>D: Persist scores, check L1 early-abort / stage promotion

    Note over D,H: Between-Run Window (No active timed inference)
    D->>I: Stop & remove Model A container; verify VRAM freed
    D->>H: Fetch Model B GGUF weights to ~/.local/share/modelseek/cache
    D->>I: Start Model B Stage-1 smoke test (Stage-1-First priority)
```

### 3.3 Cargo Workspace & Repository Layout

```text
modelseek/
├── Cargo.toml                  # Workspace manifest (Rust stable, edition 2024)
├── design.md                   # This document
├── crates/
│   ├── ms-core/                # Shared domain types, IPC wire DTOs, scoring/Pareto math, config structs
│   ├── msd/                    # Background daemon binary
│   │   ├── main.rs             # CLI flags (--daemon, --foreground), flock, idle timer
│   │   ├── ipc.rs              # Unix domain socket HTTP/JSON + SSE server (axum)
│   │   ├── hw.rs               # Hardware prober (CPU, NVML, /dev/dri, /dev/accel, RAPL)
│   │   ├── hopper.rs           # Live priority queue, staged elimination, matrix expansion
│   │   ├── artifacts.rs        # HF Hub resolver, GGUF downloader, SHA-256 verification, cache GC
│   │   ├── backend/
│   │   │   ├── mod.rs          # BackendAdapter trait
│   │   │   ├── llamacpp.rs     # MVP: CPU, CUDA, Vulkan llama-server adapter
│   │   │   ├── openvino.rs     # Phase 2a: Intel NPU + iGPU adapter
│   │   │   ├── vllm.rs         # Phase 2b: NVIDIA FP8/NVFP4/AWQ adapter
│   │   │   └── ollama.rs       # Phase 2c: Ollama adapter
│   │   ├── docker.rs           # bollard wrapper, isolated networks, device passthrough, reaper
│   │   ├── proxy.rs            # In-process OpenAI-compat recording proxy
│   │   ├── sandbox.rs          # OpenCode invocation, timeout/kill, git patch extraction
│   │   ├── evaluator.rs        # Independent hidden-test container runner
│   │   ├── telemetry.rs        # 1Hz host/cgroup/NVML/RAPL sampler
│   │   └── db.rs               # SQLite WAL migrations & queries
│   ├── msc/                    # Thin CLI client binary (auto-spawns msd)
│   │   ├── main.rs             # clap command tree
│   │   ├── client.rs           # Unix socket HTTP/SSE client + auto-spawn handshake
│   │   └── render.rs           # Leaderboard tables, quant-cliff view, Pareto markers, JSON/CSV/MD
│   └── ms-bridge/              # Tiny static TCP->UDS forwarder (127.0.0.1:18080 -> /run/ms/proxy.sock)
│                               #   bind-mounted :ro into --network none sandboxes
├── docker/
│   ├── sandbox.Dockerfile      # Slim Ubuntu 24.04 dev image (git, rustc/cargo, gcc, python3, coreutils)
│   └── llama-vulkan.Dockerfile # Thin Mesa Vulkan + llama-server image (when upstream tag lacks recent Intel ICD)
└── suites/                     # Built-in starter test fixtures
    ├── l1-agent/               # A01..A08 agent functionality smoke tests
    └── l2-fundamentals/        # B01..B12 deterministic SE fundamentals tests
```

### 3.4 Host Storage Layout & `/` Filesystem Protection (Hard Invariant)

Because Linux workstations commonly keep `/` relatively small while placing bulk storage on `/home` (or a dedicated data partition), ModelSeek enforces a **hard invariant: zero Docker-managed volumes and zero container runtime writes to `/`**:

| Path | Default Location | Purpose |
| --- | --- | --- |
| **Config** | `$XDG_CONFIG_HOME/modelseek/config.toml` (`~/.config/modelseek/config.toml`) | Data dir, idle timeout, HF token path, suite paths, default matrix knobs |
| **Runtime IPC** | `$XDG_RUNTIME_DIR/modelseek/{msd.sock,msd.lock,msd.pid}` | Unix socket, atomic startup lock, PID file (tmpfs in `/run/user/$UID`) |
| **Data Root** | `$XDG_DATA_HOME/modelseek` (`~/.local/share/modelseek`, on a non-`/` data filesystem) | **All** persistent and ephemeral disk data: |
| ├─ `modelseek.db` | `<data_root>/modelseek.db` | SQLite WAL database |
| ├─ `cache/models/` | `<data_root>/cache/models/<sha256_prefix>/` | Downloaded GGUF / safetensors / IR weights (bind-mounted `:ro` into containers) |
| ├─ `cache/toolchains/` | `<data_root>/cache/toolchains/{cargo,pip}/` | Shared build/crate caches (bind-mounted into sandbox/evaluator containers) |
| ├─ `tools/` | `<data_root>/tools/opencode-<ver>/opencode` | Pinned OpenCode ELF binaries |
| ├─ `configs/` | `<data_root>/configs/<config_id>/inference.log` | Streamed inference container stdout/stderr (captures model load, CUDA/Vulkan init, OOM) |
| ├─ `runs/` | `<data_root>/runs/<run_id>/` | `stream.jsonl` (unified sequenced log), `events.jsonl`, `proxy_trace.jsonl`, `patch.diff`, `eval.log`, `sandbox_stderr.log` |
| └─ `work/` | `<data_root>/work/<run_id>/{repo,eval_repo,tmp,home}/` | Ephemeral bind-mounted workspace, `/tmp`, and container `$HOME` dirs (deleted after run) |

**Hard Storage Invariants & Preflight Guards**:
1. **No Docker Named or Anonymous Volumes (Ever)**: `msd` **never** creates Docker volumes (`docker volume create` / `Volumes` under `/var/lib/docker/volumes`), which would land on `/`. Furthermore, before launching any container, `msd` inspects `image.Config.Volumes` via `bollard::inspect_image` and explicitly bind-mounts every image-declared volume path into `<data_root>/work/<run_id>/` so third-party `Dockerfile` `VOLUME` directives can **never** silently spawn anonymous volumes on `/`. Every container removal passes `RemoveContainerOptions { force: true, v: true }`.
2. **Read-Only Container Rootfs (`--read-only`) + Host UID/GID (`--user <uid>:<gid>`)**: Inference, Sandbox, and Evaluator containers all run with `readonly_rootfs = true` and `--user <host_uid>:<host_gid>` (retaining `--group-add <render_gid>` where GPU/NPU access is required). This physically prevents accidental writes into Docker's `overlay2` writable layer under `/var/lib/docker` on `/`, AND ensures all files written into `<data_root>/work/<run_id>/` are owned by the host user so `msd` can delete them cleanly with zero `sudo`.
3. **Non-`/` Data Root Enforcement**: At startup, `msd` checks the mountpoint / device ID (`statvfs` + `/proc/self/mountinfo`) of `<data_root>` and refuses to start if `<data_root>` resolves to `/` (unless an explicit `--allow-root-fs` override is passed).
4. **Docker Image & Rootfs Preflight**: Before pulling any Docker image, `msd` queries `DockerRootDir` (`docker info`) free space via `statvfs` and refuses to pull if free space on the Docker root filesystem would drop below `3 GiB`. Note: because `llama.cpp:server-cuda` + `server-vulkan` + `sandbox-dev` images collectively consume ~6–9 GiB (and Phase 2 `vllm`/`openvino` images add 10+ GiB), `msc hw` explicitly flags when `DockerRootDir` resides on `/` with <20 GiB free and prints instructions to prune unused images or relocate Docker's `data-root` onto `/home`.
5. **Bounded Automatic Model Cache**: Completed model weights stay cached up to an adaptive storage budget (`50%` of free disk headroom above `min_free_disk_gb` / `min_free_disk_pct`, or explicit `max_model_cache_gb`), with incremental priority/LRU eviction and automatic pinning of top-N, Pareto-frontier, and Stage-3 finalist models (see [Section 4.13](#413-intelligent-storage-lifecycle--automatic-disk-hygiene)). Model weights are **never** copied into Docker images.

---

## 4. `msd` Background Service Detailed Design

### 4.1 Lifecycle, Auto-Spawn, Idle Shutdown & Crash Recovery

- **Auto-spawn by `msc` (with offline read-only fallback)**:
  1. `msc` attempts to connect to `$XDG_RUNTIME_DIR/modelseek/msd.sock`.
  2. If `msd` is running, all commands talk to `msd` over the Unix socket (combining real-time in-memory progress with persisted SQLite state).
  3. On `ENOENT` or `ECONNREFUSED`:
     - **Pure read-only queries** (`msc status`, `msc queue list`, `msc leaderboard`, `msc report`, `msc runs`, `msc inspect`, `msc logs <past_run_id>`) do **not** needlessly spawn `msd`; they report `daemon: stopped (idle)` and read `<data_root>/modelseek.db` and persisted log files directly in read-only mode so historical results, logs, and queues remain queryable instantaneously at any time.
     - **Mutating / live commands** (`msc add`, `msc watch`, `msc hw --refresh`, `msc queue pause|resume|prioritize|drop`, `msc gc`, `msc suite validate`) acquire an advisory `flock` on `$XDG_RUNTIME_DIR/modelseek/msd.lock`, re-check the socket (preventing double-spawn races), fork `msd --daemon` detached via `setsid()` with logs redirected to `<data_root>/logs/msd.log`, and poll `GET /v1/health` (50 ms backoff, 5 s timeout) before sending the request.
- **Idle auto-shutdown**:
  - `msd` tracks `last_activity_at` (updated on every IPC request, SSE client disconnect, or completed/started run).
  - When the hopper has **no `ready`/`running`/`resolving` work** AND **no active SSE watchers** AND `now - last_activity_at >= idle_timeout` (default `4h`, configurable in `config.toml`), `msd` performs graceful shutdown: stops any warm inference container, runs `PRAGMA wal_checkpoint(TRUNCATE)`, removes `msd.sock`, and exits `0`.
  - Active runs or queued work always inhibit idle shutdown.
- **Crash recovery & container reaper**:
  - Every Docker container and network created by `msd` carries labels: `modelseek.managed=true`, `modelseek.instance=<boot_uuid>`, `modelseek.role=inference|sandbox|evaluator`.
  - On startup, `msd` scans Docker for any leftover `modelseek.managed=true` containers/networks from prior crashed instances and force-removes them.
  - Any SQLite `runs` rows stuck in `status = 'running'` from a prior crash are transitioned to `status = 'interrupted'` and automatically re-queued so work resumes cleanly from the last completed task boundary.

### 4.2 Hardware Prober & Static Feasibility Matrix

At daemon boot (and on `msc hw --refresh`), `msd` probes the host and records a `hardware_profiles` snapshot (hashed by CPU model, RAM, GPU models/VRAM, driver versions, NPU presence):

| Target ID | Discovery Mechanism | Recorded Attributes | Docker Passthrough |
| --- | --- | --- | --- |
| `cpu` | `/proc/cpuinfo`, `/sys/devices/system/cpu`, `/proc/meminfo`, `/sys/class/powercap/intel-rapl*` | Model, core count, P/E topology, AVX2/VNNI/AVX512 flags, total RAM, RAPL availability | `--cpuset-cpus` (optional pinned affinity), `--memory` cap |
| `gpu:nvidia` | `nvml-wrapper` (fallback: `nvidia-smi --query-gpu`) + Docker `nvidia` runtime check | GPU name, VRAM MiB, driver version, compute capability | `DeviceRequest { driver: "nvidia", count: 1, capabilities: [["gpu"]] }` |
| `gpu:intel` | Scan `/dev/dri/renderD*` + sysfs vendor ID `0x8086` (`PCI_VENDOR_INTEL`) | PCI device ID, render node path (`/dev/dri/renderD128` or `129`), `render` GID | `--device /dev/dri/<node>` + `--group-add <render_gid>` |
| `npu:intel` | Check `/dev/accel/accel0` + sysfs `ivpu` driver | Device path, driver version, `render` GID | `--device /dev/accel/accel0` + `--group-add <render_gid>` |

*(Note: Passing `--group-add <render_gid>` via Docker allows containers to access `/dev/dri/renderD*` and `/dev/accel/accel0` even when the host user is in `docker` but not directly in `render`, with zero `sudo`.)*

**Static Feasibility Filter (Stage 0)**:
Before enqueueing a `(model_artifact, hardware, backend, context_size, kv_quant)` config, `msd` estimates required memory:
- `mem_weights = artifact.size_bytes * 1.05` (5% runtime overhead)
- `mem_kv = 2 * n_layers * n_kv_heads * head_dim * context_size * bytes_per_kv_elem` (parsed directly from GGUF header metadata or HF `config.json`!)
- `mem_total = mem_weights + mem_kv + 1.5 GiB` (compute scratch/activations)
- **Rules**:
  - `gpu:nvidia` full-offload (`ngl=999`): feasible iff `mem_total <= 0.92 * vram_bytes`. If exceeded, a **hybrid CPU+GPU offload** config (`--fit on`, fitting within VRAM + RAM) is generated instead. `--quant best` picks the most precise quant that fits either way (8-bit, then 16-bit, then smaller): speed never decides which quant is tested.
  - `cpu` / `gpu:intel` (unified RAM): feasible iff `mem_total <= 0.80 * host_ram_bytes`; else `skipped:ram_oom`.
  - Backend-device-format mismatch (e.g., GGUF on `openvino`, or `npu:intel` before `OpenVinoAdapter` is enabled): `skipped:unsupported_backend_device`.

### 4.3 The Qualification Hopper & Matrix Scheduler

Instead of a static batch runner, `msd` maintains a **persistent reactive Hopper** in SQLite.

#### Live Mid-Run Ingestion (`msc add`)
When the user runs `msc add <spec>` while `msd` is busy qualifying other models:
1. `msd` inserts a `models` record (`status = 'resolving'`) and returns immediately (<50 ms) with the model ID.
2. A lightweight async metadata task queries the HuggingFace Hub API (`GET /api/models/<repo>`) to enumerate available pre-quantized files (GGUF files, architecture metadata, size) and expands the candidate into feasible `configs` rows (`status = 'queued'`, with `model_artifacts.local_path = NULL` until fetched).
3. **Scientific Control for Downloads**: Weight downloads NEVER run concurrently with an active inference/sandbox/eval step (which would distort disk IO, CPU utilization, RAM page cache, and RAPL energy). Instead, `msd`'s serial loop checks for high-priority uncached `queued` configs **between** atomic runs (or between config switches), transitions the config to `status = 'fetching'`, and pulls weights cleanly in a dedicated non-timed phase.

#### Matrix Variables
Each `config` is a canonical JSON + SHA-256 fingerprint over:

| Dimension | Example Values (MVP) | Notes |
| --- | --- | --- |
| `model_id` | `Qwen/Qwen3-Coder-30B-A3B-Instruct` | Canonical HF model identifier |
| `quantization` | `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0` (or `Q3_K_M`, `IQ4_XS`) | Auto-discovered from HF or user-filtered |
| `hardware` | `gpu:nvidia`, `cpu`, `gpu:intel` (`npu:intel` Phase 2) | Auto-probed active targets |
| `backend` | `llama.cpp` (`openvino`, `vllm`, `ollama` Phase 2) | Adapter name + pinned container image digest |
| `context_size` | `32768` (default); sweepable `8192`, `16384`, `32768`, `65536` | Must accommodate OpenCode system prompt + multi-file edits |
| `kv_cache_type` | `q8_0` (CUDA/CPU default), `f16` (Vulkan iGPU default), `q4_0` | Key lever to fit larger models/contexts in discrete GPU VRAM |
| `flash_attn` | `on` (default where supported), `off` | Recorded explicitly |
| `threads` / `ngl` | `cpu`: physical P+E tuning; `gpu`: `ngl=999` (or hybrid) | Recorded explicitly |
| `sampling` | `temp=0.2`, `top_p=0.95`, `seed=42` | Fixed control across all models |
| `tool_parser` | `--jinja` (native chat template from GGUF metadata) | Exact template hash recorded in DB |

#### Priority Scheduling Policy (Minimum Wall-Clock to Best Model)
The serial loop selects the next work unit using a deterministic priority tuple:

1. **Config locality first (within current stage)**: If an inference container is already warm for `config C` and `C` still has remaining tasks in its *current stage* (and hasn't triggered early-abort), finish `C`'s current stage before tearing down the container. This amortizes model load times (10–60s) and future NPU compile times.
2. **Stage-1-First for newcomers**: Whenever a stage completes (or config switches), any newly added Hopper config awaiting **Stage 1 (L1 smoke)** preempts queued Stage 2 / Stage 3 work (respecting explicit user `--priority` boosts). Result: bad newcomers fail fast in ~2 minutes, and strong newcomers immediately enter Stage 2 competition before hours are spent on Stage 3 repeats of mediocre earlier models.
3. **Stage 2 before Stage 3**: Finish Stage 2 screening across all surviving configs before committing to expensive Stage 3 (`N=3` repeats) on the top-`K` finalists.
4. **Promotion & Pruning Rules (Staged Mode)**:
   - **Stage 1 (L1, 8 tasks)**: Fail-fast aborts immediately upon reaching `2` L1 failures (`fail_fast_failures = 2`, saving up to 6 runs per broken config) and marks the config `disqualified`. A config with `0` failures advances directly to Stage 2; a config with `1` failure (`7/8 = 87.5%`) triggers a single confirmation repeat of the failed task (or advances only if the overall L1 pass rate across repeats reaches `l1_min_pass_rate = 0.95`, configurable).
   - **Stage 2 (L2, 12 tasks)**: After all L2 tasks complete for a config, promote it to the Stage-3 L3 screen if its L1+L2 weighted score is within `15%` of the current Stage 2 leader. L1+L2 are a gate, not a ranking: the top models all score 100% there.
   - **Stage 3 (L3 screen, each task once)**: A config that finished its screen waits. When no config has L1, L2 or screen work left, all waiting configs are ranked together by L3 screen score (with configs already in or through finals, excluding dropped/errored/held ones): the top `K=3` (configurable) or within the margin of the best go to Stage 4; the rest complete.
   - **Stage 4 (L3 finals, `R=3` repeats in all)**: Run the remaining repeats; compute confidence intervals and final leaderboard.
5. **`--brute-force` Mode**: Disables Stage 1 early-abort and Stage 2 pruning; runs every feasible `(config, task, repeat)` in the requested suite.

#### Serial Execution & Clean Teardown Contract
Between config switches in the serial worker:
1. Stop and remove the previous inference container (`docker stop -t 10` -> `docker rm -f`).
2. Wait until VRAM/RAM is visibly reclaimed (poll NVML used VRAM < baseline + 512 MiB or 10 s timeout for `gpu:nvidia`).
3. Only then fetch next weights (if uncached) and start the next inference container.

*Extensibility seam*: The worker pulls jobs from a `SlotScheduler` trait returning `Vec<WorkUnit>` (length 1 in MVP). Post-MVP parallel execution (e.g., running `npu:intel` alongside `gpu:nvidia`, or Experiment 5's concurrent `cargo build` load generator) plugs into `SlotScheduler` without altering the runner, proxy, or DB schema.

### 4.4 `BackendAdapter` Trait & Runtime Specifications

```rust
#[async_trait]
pub trait BackendAdapter: Send + Sync {
    fn name(&self) -> &'static str;
    fn supported_devices(&self) -> &'static [HardwareTarget];
    fn supported_formats(&self) -> &'static [ArtifactFormat];

    /// Estimate VRAM and Host RAM bytes required for this config.
    fn estimate_memory(&self, spec: &ConfigSpec, artifact: &ArtifactMeta) -> MemoryEstimate;

    /// Build the Docker container spec (image, args, env, device mounts, port).
    fn build_container_spec(&self, spec: &ConfigSpec, ctx: &LaunchContext) -> Result<ContainerSpec>;

    /// Probe container readiness (e.g. GET /health returns 200 OK and model loaded).
    async fn wait_ready(&self, endpoint: &Url, timeout: Duration) -> Result<LoadTelemetry>;

    /// Optional backend-native metrics scrape (e.g. Prometheus /metrics).
    async fn scrape_metrics(&self, endpoint: &Url) -> Option<BackendMetrics>;
}
```

#### MVP Adapter: `LlamaCppAdapter` (`llama.cpp`)
Uses pinned container images per device flavor (digest-pinned in `config.toml`), always launched with `--read-only`, zero Docker volumes, `<data_root>/cache/models:/models:ro`, and `<data_root>/work/inf_tmp:/tmp:rw`:
- **`cpu`**: `ghcr.io/ggml-org/llama.cpp:server`
  - Args: `--model /models/<file> --host 0.0.0.0 --port 8080 --ctx-size <ctx> --threads <t> --jinja --metrics --cache-type-k <kv> --cache-type-v <kv> --flash-attn <fa> --n-gpu-layers 0`
- **`gpu:nvidia` (CUDA)**: `ghcr.io/ggml-org/llama.cpp:server-cuda`
  - Docker: NVIDIA runtime (`count=1`).
  - Args: same + `--n-gpu-layers 999` (or computed hybrid layer count if enabled).
- **`gpu:intel` (Intel iGPU Vulkan)**: `ghcr.io/ggml-org/llama.cpp:server-vulkan` (or repo's thin `docker/llama-vulkan.Dockerfile` bundling Ubuntu 24.04 Mesa `mesa-vulkan-drivers` + upstream `llama-server` Vulkan build).
  - Docker: `--device /dev/dri/<intel_render_node>`, `--group-add <render_gid>`, env `GGML_VULKAN_DEVICE=0`.
  - Args: same + `--n-gpu-layers 999` (defaults to `f16` KV cache and `--flash-attn off` on Vulkan for broad Mesa ANV stability).
- **Health & Load Time**: Polls `GET /health` (`503` while loading -> `200` when ready); wall-clock elapsed duration recorded as `model_load_secs`.
- **Load check** (`crates/msd/src/load_check.rs`), once per load, before any scored run: the context the server actually serves (`/props` `n_ctx`) must be the config's, and one tool call under the config's own settings must come back parsed. Tool-call markup left as text in the content or reasoning means the chat template or llama.cpp's parser does not handle the model's format: so is the server rejecting the tools request (HTTP 4xx/5xx, e.g. a template that throws when tools are present). Either way the config is marked `error` with the excerpt (only if still running: a pause or drop made during the check stands) instead of being scored as the model failing. A model that simply does not call, a reply cut off at the token cap, or a probe that cannot run is logged only. The check races shutdown, so a stop never leaves the server running.
- **Tool Calling**: `--jinja` enables GGUF-embedded chat templates and OpenAI tool-call parsing; `msd` reads the template metadata from the GGUF header and stores its SHA-256 in `configs.chat_template_hash` so broken tool parsers are immediately diagnosable.

#### Phase 2 Adapters (Specced on Identical Trait)
- **`OpenVinoAdapter` (Phase 2a — unlocks `npu:intel` + `gpu:intel` OV)**:
  - Container: OpenVINO Model Server (`openvino/model_server`) or `openvino-genai` serving image with Intel NPU Level Zero / `intel-driver-compiler-npu` userspace libs.
  - Docker: `--device /dev/accel/accel0 --group-add <render_gid>` (NPU) or `--device /dev/dri/<node> --group-add <render_gid>` (iGPU).
  - Mounts persistent NPU compilation cache `<data_root>/cache/ov-npu/` so `npu_compile_secs` is measured on cold start and amortized across tasks.
  - Consumes pre-exported `OpenVINO/*-int4-ov` / `INT8` / `FP16` IR directories.
- **`VllmAdapter` (Phase 2b — unlocks NVIDIA CUDA NVFP4/FP8/AWQ/GPTQ)**:
  - Container: `vllm/vllm-openai` with NVIDIA runtime, `--max-model-len <ctx>`, `--enable-auto-tool-choice`, `--tool-call-parser <family>`, `--kv-cache-dtype <fp8|auto>`.
  - Consumes HF safetensors / FP8 / NVFP4 / AWQ / GPTQ repos directly.
- **`OllamaAdapter` (Phase 2c)**:
  - Container: `ollama/ollama` (isolated from host `/usr/local/bin/ollama` so experiments don't mutate user models) with bind-mounted `<data_root>/cache/ollama`.

### 4.5 Model & Quantization Artifact Manager

When the user supplies a model identifier (`msc add <input>`), the resolver supports four input forms:
1. **Explicit quant repo + file**: `bartowski/Qwen_Qwen3-Coder-30B-A3B-Instruct-GGUF:Q5_K_M`
2. **Base HF repo ID**: `Qwen/Qwen3-Coder-30B-A3B-Instruct`
   - Resolver checks in order:
     1. Does the base repo itself contain `.gguf` files?
     2. Search HF Hub API (`author` filter against configurable trusted quantizer list: `["ggml-org", "unsloth", "bartowski", "lmstudio-community", "Qwen", "mistralai"]`) matching the base model name + `-GGUF`.
     3. Select requested quant set (default MVP sweep: `["Q4_K_M", "Q8_0"]` for fast signal, or full `["Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]` when `--quant-sweep` is set).
     4. Pin exact repo commit SHA + file OID/SHA-256 + split-GGUF shard list (e.g., `*-00001-of-00002.gguf`)!
     5. **Keep the pin current**: results describe the exact files tested, and publishers replace files (a fixed quant, an updated fine-tune). Between runs, the serial worker compares each artifact in use (not dropped, errored or skipped) with its repo's `main` once its last check is older than 24 h (never-checked artifacts at once, so before a model's first run): one `GET /api/models/{repo}/revision/main?blobs=true` per repo, which lists every file's LFS SHA-256. If a file changed, a new artifact is pinned to the new commit, every config on the old one switches to it and starts again at L1 (Paused configs stay paused) with its runs archived to `superseded_runs`, and the old weights are unloaded and deleted. A file gone upstream is logged and the tested copy kept; a failed check is retried after an hour.
3. **Direct HuggingFace URL** (e.g., pasted from browser/AI search).
4. **Local GGUF file path**: `file:///path/to/model.gguf` (hashed and indexed without copying).

**HF Authentication**: If a model is gated, `msd` reads `HF_TOKEN` from `config.toml` or `~/.cache/huggingface/token` strictly inside `msd`'s download client—tokens are NEVER passed into any Docker container.

### 4.6 In-Process OpenAI-Compatible Telemetry Proxy

OpenCode does not reliably expose backend-internal timings (TTFT, prompt prefill tok/s vs. decode tok/s, malformed tool-call JSON before OpenCode retries). Therefore, **`msd` embeds a lightweight HTTP reverse proxy (`axum`/`hyper`) between OpenCode and the inference container**:

- Listens on a per-run Unix domain socket `<data_root>/work/<run_id>/proxy.sock` (`chmod 0600`), bind-mounted into the `--network none` sandbox container at `/run/ms/proxy.sock` (bridged to `http://127.0.0.1:18080/v1` inside the sandbox by `ms-bridge`). Forwards upstream requests to the inference container's loopback-bound port (`127.0.0.1:<inf_port>`).
- Removes the client's own sampling fields and sends every sampling value explicitly (temperature, top_p, top_k, min_p, presence and repeat penalty), each from the most specific source that sets it: the overrides the model's Hugging Face card indicates for coding/agentic use (`crates/ms-core/model-settings.toml`, which also holds chat-template kwargs), else the maker's GGUF defaults (`general.sampling.*`, stored with the artifact's GGUF metadata), else the base model's `generation_config.json` (cached under `cache/generation-config/`), else neutral (no top-k/min-p truncation, top_p 1.0, temperature 1.0, no penalties), never llama.cpp's own built-in defaults. Plus a per-run seed (distinct per repeat). Tool definitions and messages pass through untouched. Each run records the resolved values and their sources (`settings_json`) and a stamp (policy `card-v2`); at startup, runs measured under other settings are archived and run again, except card-v1 runs that sent exactly the same values.
- Intercepts SSE (`text/event-stream`) chunks in pass-through mode (zero buffering latency):
  - `t_req_start`: request received by proxy
  - `t_first_token`: timestamp of first non-empty `delta.content` / `delta.reasoning_content` / `delta.tool_calls` chunk -> **`TTFT = t_first_token - t_req_start`**
  - `t_req_end`: `[DONE]` received
  - Extracts `usage` (`prompt_tokens`, `completion_tokens`, `reasoning_tokens`) and `llama-server`'s native `timings` object (`prompt_ms`, `prompt_per_second`, `predicted_ms`, `predicted_per_second`, `cache_n`, `prompt_n`) when present; falls back to proxy-computed `decode_tok_s = (completion_tokens - 1) / (t_req_end - t_first_token)` for engines without `timings` (e.g., vLLM/OpenVINO).
  - Prompt-cache health: each turn's trace records `prompt_cached` (`cache_n`, prompt tokens reused from llama-server's cache) and `prompt_processed` (`prompt_n`, tokens it had to process). At run end the run log gets `[proxy] prompt cache: reused X of Y prompt tokens (Z%), cache lost on N of M turns`. M counts the turns that could reuse a prompt (each turn with cache figures after the first); a turn lost the cache when it reused less than half of the previous such turn's prompt. Comparing with the previous prompt, not with the new tokens, keeps a large appended tool result from looking like a loss. Hybrid-attention models are reported to lose the cache in agent loops (llama.cpp #21383, #22384), and the time budget charges them for the reprocessing; this makes that visible per model.
- **Agent Reliability Diagnostics** (computed from proxy trace + OpenCode `events.jsonl`):
  - `valid_tool_calls` vs. `malformed_tool_calls` (invalid JSON arguments, unknown tool names, raw XML/JSON tool syntax leaked into `content` instead of `tool_calls`, or stranded in the reasoning of a turn that produced nothing else).
  - A turn that ends inside its reasoning (no text, no parsed tool call, non-empty `reasoning_content`) is marked `ended_in_reasoning` in the trace with the reasoning's last 4000 characters, logged as ` ended_in_reasoning=YES` on the run log's proxy line (also when the stream is cut before its finish chunk), and surfaced as a warning and turn note in `msc inspect`. The agent never shows reasoning, so to it such a turn is empty and the session ends with no patch. Observed on Qwen4 across quants (UD-IQ3_XXS, UD-Q4_K_M, Q8_0), where long planning turns stop mid-thought/mid-word inside `<think>` with `finish_reason: "stop"` and `truncated = 0` (either unstreamed tokens swallowed by the parser, mid-thought EOS such as `<|endoftext|>`/248044 alongside `<|im_end|>`/248046, or an unclosed think block keeping tool-call markup in `reasoning_content`, llama.cpp #20809). Because such a turn can have generated more tokens than it streamed, for a turn the server finished (not a stream cut before its finish chunk) the proxy keeps beside the trace `lost_turn_<seq>.request.json`, the exact request sent upstream, and `lost_turn_<seq>.generated.txt`, the raw generated text read from llama-server's `GET /slots` (msd starts it with `LLAMA_SERVER_SLOTS_DEBUG=1`, which keeps the last generation's text and does not change generation); the trace line names them and quotes the text after the streamed reasoning (`unstreamed_chars`, `unstreamed_head`), or says why it could not be read (`generated_unavailable`, e.g. the slot already holds another generation). GC prunes these files with the traces.
  - `reasoning_tokens`: the server's `usage.completion_tokens_details.reasoning_tokens` when reported; llama.cpp never reports it, so otherwise the number of streamed `reasoning_content` pieces (about one per generated token; a lower bound, since llama.cpp may join several tokens in one piece).
  - `repeated_identical_calls` (same tool + identical args called >=3 times consecutively -> loop detector can optionally terminate infinite loops early after `max_loop_repeats`, saving wall-clock time!).
  - `failed_edit_attempts`, `context_compactions`, `total_requests`, `inference_wait_secs` vs. `tool_exec_secs`.
  - Turn cap (`max_turns_l1/l2/l3`, default 0 = none: the run's time budget bounds a run, and a cap only stopped slow, careful models that were making progress). If set, reaching it stops the agent with run status `turn_limit`, logged "turn limit reached" (` turn_limit=STOP` on the proxy line). It is not a loop: a run stopped by the loop detector is `loop_abort`. At msd start, failed `turn_limit` runs that the current caps would not have stopped are re-run where the outcome could change (the same rule as timeouts from an older time rule).
- Persists every turn to `llm_requests` table and writes full raw JSONL to `<data_root>/runs/<run_id>/proxy_trace.jsonl`.

### 4.7 Ephemeral Agent Sandbox & Independent Evaluator

#### Network Isolation (Mathematical Zero-Internet via `--network none` + UDS Bridge)
- Both the **Agent Sandbox** and **Independent Evaluator** containers launch with **`--network none`** (no eth0, no routing table, no DNS, no Docker bridge firewall/UFW interactions, zero host TCP ports exposed).
- To let OpenCode reach `msd`'s Telemetry Proxy without exposing any network interface, `msd` binds the per-run `axum` proxy to a Unix domain socket (`<data_root>/work/<run_id>/proxy.sock`) and bind-mounts it into the Sandbox at `/run/ms/proxy.sock` alongside our tiny static Rust helper binary `ms-bridge` (`/usr/local/bin/ms-bridge:ro`).
- The sandbox entrypoint starts `ms-bridge 127.0.0.1:18080 /run/ms/proxy.sock` in the background (loopback-only inside the container's isolated network namespace) and points OpenCode's custom provider at `http://127.0.0.1:18080/v1`.
- **Result**: The agent sandbox has **zero internet access**, zero LAN access, zero access to host loopback services, and zero direct access to the inference container—its sole egress is the single recorded `proxy.sock` channel, 100% immune to Ubuntu `ufw`/iptables rules.
- The socket is bound through `/proc/self/fd/<dirfd>/proxy.sock`, a descriptor of its directory, not its real path. Linux creates the server end of each connection in the connecting (sandbox) network namespace under the listener's bound name, so the sandbox can read that name in its `/proc/net/unix`; a real-path bind showed the host's home and data directories to a model probing its sandbox. The Docker e2e test fails if the host path is visible.

#### Sandbox Execution Flow
1. Materialize clean working copy of task repo into `<data_root>/work/<run_id>/repo` (excluding `hidden/`).
2. Write generated `opencode.json` configuring a single custom OpenAI-compatible provider pointing at `http://127.0.0.1:18080/v1` with fixed agent instructions and auto-approved sandbox tools.
3. Run `setup.sh` (if present) inside the sandbox container before starting the clock (e.g., priming build cache or compiling baseline).
4. Launch `opencode run --standalone --model modelseek/<config_id> --agent build --format json --auto "$(cat /workspace/.ms_prompt.md)"` inside the sandbox container with:
   - **Isolation & storage invariants**: `--network none`, `--read-only`, `--user <host_uid>:<host_gid>`, and **zero Docker-managed volumes** (zero writes to `/var/lib/docker` on `/`, all files host-user-owned).
   - Read-only bind-mounts: pinned `opencode` binary (`/usr/local/bin/opencode:ro`), `ms-bridge` (`/usr/local/bin/ms-bridge:ro`), prompt file (`:ro`), `opencode.json` (`:ro`), offline toolchain cache (`<data_root>/cache/toolchains:ro` with `CARGO_NET_OFFLINE=true`).
   - Read-write bind-mounts (all under `<data_root>` on `/home`): `/workspace` (`<data_root>/work/<run_id>/repo`), `/tmp` (`<data_root>/work/<run_id>/tmp`), `/home/agent` (`<data_root>/work/<run_id>/home`), `/run/ms/proxy.sock`.
   - Resource limits: `--pids-limit 512`, `--memory` cap (preventing runaway agent compiles from OOM-killing the inference server or host).
   - Time budget (`task.timeout_secs`, default 300s for L1, 900s for L2, 1800s for L3) on a normalized clock: tool time counts in real time, LLM time as if the model ran at the reference speed (`llm_ref_*_tok_s`), so a slow model gets the same amount of work as a fast one. A hard real-time cap (`run_wall_cap_factor` times the real time the budget takes at the model's own speed, floored at 1/20 of the reference) stops hangs without cutting slow models short. On expiry: `SIGTERM` -> 15s grace -> `SIGKILL` + container removal.
5. Stream container stdout (`events.jsonl`) and stderr (`sandbox_stderr.log`) live line-by-line via `bollard::container::logs(follow=true)` into `<data_root>/runs/<run_id>/stream.jsonl` and the run's live broadcast channel (see [Section 4.12](#412-qualification-log-streaming--persistence-live--historical)).
6. Extract candidate patch from `/workspace`: `git add -N .` (for new non-ignored files) + `git diff HEAD` -> saved to `<data_root>/runs/<run_id>/patch.diff`. Check diff stats (`files_changed`, `lines_added`, `lines_deleted`, `unrelated_files_touched`).
7. Destroy sandbox container and remove `<data_root>/work/<run_id>/repo`.

#### Independent Evaluator Flow
Cutoff runs (`timeout`, `loop_abort`, `turn_limit`) are still evaluated on whatever `patch.diff` is on disk when the sandbox stops (only `cancelled` runs and daemon shutdown skip evaluation). If the patch passes the hidden grader, `passed = 1` and the run scores as a full pass; `msc runs --status failed` matches that verdict (`passed = 0`, or unevaluated `timeout`/`loop_abort`/`turn_limit`/`error`).
1. Materialize a **second fresh copy** of the base task repository into `<data_root>/work/<run_id>/eval_repo`.
2. Apply `patch.diff` (`git apply --check` && `git apply`); if patch is empty or fails to apply, record `patch_apply_ok = false` -> `FAIL`.
3. Launch fresh Evaluator container (`--network none`, `--read-only`, `--user <host_uid>:<host_gid>`, zero Docker-managed volumes) with bind-mounts under `<data_root>`:
   - `/workspace`: `<data_root>/work/<run_id>/eval_repo` (rw)
   - `/tmp`: `<data_root>/work/<run_id>/eval_tmp` (rw)
   - `/hidden`: task's `hidden/` directory (`:ro`)
   - Offline toolchain cache (`<data_root>/cache/toolchains:ro`, `CARGO_NET_OFFLINE=true`)
4. Execute `/hidden/evaluate.sh /workspace`, which emits structured JSON (or exit code + JUnit/TAP parsed into JSON):
   - `compiled: bool`
   - `fail_to_pass_passed / fail_to_pass_total`
   - `pass_to_pass_passed / pass_to_pass_total`
   - `spec_compliant: bool`
   - `passed: bool` (true iff `compiled && fail_to_pass == 100% && pass_to_pass == 100% && spec_compliant`)
5. Destroy evaluator container and workspace; update the `runs` row's evaluation columns and save `eval.log`.

### 4.8 System & Hardware Telemetry Sampler

While a run is active, `msd` runs a 1 Hz Tokio background sampler collecting:
- **Host memory**: `/proc/meminfo` -> peak & mean RAM GiB, swap delta bytes (`pgswpout`/`SwapTotal - SwapFree`).
- **Container cgroups**: `bollard::container::stats` for both inference container and sandbox container -> peak inference RSS GiB, inference CPU%, sandbox CPU%.
- **NVIDIA dGPU**: `nvml-wrapper` -> peak VRAM GiB, mean GPU util%, mean power draw (W) -> integrated GPU energy (Wh).
- **CPU/Package Energy**: Intel RAPL `/sys/class/powercap/intel-rapl:0/energy_uj` (handle 32-bit wraparound) -> CPU/package energy delta (Wh). Note: on Ubuntu 24.04, if `energy_uj` permissions are `0400 root:root`, `msd` degrades gracefully (`energy_wh = NULL`) without requiring `sudo`, logging a one-time hint if the user wants RAPL readable.
- **Intel iGPU / NPU**: sysfs frequency/busy counters where exposed without root, else `NULL`.

### 4.9 Test Fixture Format (`L1` / `L2` / `L3`)

Every task (whether built-in L1/L2 under `suites/` or user-supplied external L3 repository packs under `~/.local/share/modelseek/suites/`) follows one identical directory layout:

```text
suites/l2-fundamentals/B02-rust-ring-buffer/
├── task.toml          # Metadata, difficulty, weight, timeouts, sandbox image override
├── prompt.md          # Exact task prompt given to OpenCode
├── repo/              # Initial source tree (copied cleanly per run, initialized as git repo)
│                      #   OR repo_ref.toml pointing to local bare git clone + base_commit SHA (for L3)
├── setup.sh           # Optional pre-clock workspace setup
└── hidden/            # NEVER mounted in Agent Sandbox; mounted :ro ONLY in Evaluator
    ├── evaluate.sh    # Runs build + hidden tests, outputs /tmp/eval_result.json
    └── tests/         # Hidden unit/integration/property tests (FAIL_TO_PASS + PASS_TO_PASS)
```

Example `task.toml`:
```toml
id = "B02-rust-ring-buffer"
level = "L2"                    # L1 | L2 | L3
category = "rust"               # agent | rust | c | asm | kernel | rtl | repo
weight = 3                      # Default: L1=1, L2=3, L3=5
timeout_secs = 900
sandbox_image = "modelseek/sandbox-dev:v1"  # Optional override (e.g. qemu/ghdl image for L3 kernel/RTL)
allowed_paths = ["src/**"]      # Optional; changes outside flagged as unrelated_changes
```

- **Built-in MVP fixtures (shipped in-repo)**:
  - **L1 (`suites/l1-agent/`, weight 1)**: `A01` find function, `A02` read/extract value, `A03` edit & save function, `A04` run shell cmd & interpret output, `A05` fix compile error, `A06` 5-step sequential tool chain, `A07` recover from failed shell command, `A08` edit 3 linked source files.
  - **L2 (`suites/l2-fundamentals/`, weight 3)**: `B01` BST, `B02` ring buffer, `B03` binary file parser, `B04` thread-safe LRU cache, `B05` integer overflow fix, `B06` off-by-one fix, `B07` x86-64 asm routine, `B08` refactor 300-line fn, `B09` optimize algorithm, `B10` CLI spec implementation, `B11` multi-bug debug, `B12` add comprehensive test suite.
- **External L3 fixtures (user-registered via `msc suite add <dir>`)**:
  - Real-world repo tasks (e.g., OS kernels, POSIX utilities, interpreters, compilers, or user-supplied projects) referenced by local git bare repo + pre-fix commit SHA + hidden regression tests (including unpublished/freshly constructed bugs to defeat training memorization).
  - **Offline-build requirement**: Because Sandbox and Evaluator containers run under `--network none`, every L1/L2/L3 fixture MUST build and test 100% offline (zero external network fetches during `cargo`/`pip`/`make`; Rust fixtures vendor crates via `cargo vendor` or `<data_root>/cache/toolchains/cargo` with `CARGO_NET_OFFLINE=true`).
  - Supports **Positive Control Validation** (`msc suite validate [--control-endpoint ...]`) to verify every fixture builds offline inside `--network none`, fails on the unpatched base commit (`FAIL_TO_PASS`), and passes with a known-good reference patch (and optionally a frontier cloud model on public repos).

### 4.10 Persistence Layer (SQLite `WAL`)

All state resides in `<data_root>/modelseek.db` (`PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;`):

```sql
CREATE TABLE hardware_profiles (
    id              TEXT PRIMARY KEY,  -- SHA-256 fingerprint of host HW/drivers
    hostname        TEXT NOT NULL,
    detected_at     TEXT NOT NULL,
    cpu_model       TEXT NOT NULL,
    cpu_cores       INTEGER NOT NULL,
    ram_bytes       INTEGER NOT NULL,
    devices_json    TEXT NOT NULL      -- JSON array of cpu, gpu:nvidia, gpu:intel, npu:intel
);

CREATE TABLE models (
    id              TEXT PRIMARY KEY,  -- Canonical HF repo or local ID
    display_name    TEXT NOT NULL,
    source_spec     TEXT NOT NULL,     -- Raw user input passed to `msc add`
    priority        INTEGER NOT NULL DEFAULT 100,
    status          TEXT NOT NULL,     -- resolving | active | paused | completed | dropped | error
    error_message   TEXT,
    added_at        TEXT NOT NULL
);

CREATE TABLE model_artifacts (
    id              TEXT PRIMARY KEY,  -- SHA-256 of (repo, commit_sha, filename)
    model_id        TEXT NOT NULL REFERENCES models(id),
    hf_repo         TEXT NOT NULL,
    hf_commit_sha   TEXT NOT NULL,
    filename        TEXT NOT NULL,
    shard_files_json TEXT,             -- For split GGUFs
    format          TEXT NOT NULL,     -- gguf | openvino_ir | safetensors | ollama
    quantization    TEXT NOT NULL,     -- Q4_K_M | Q5_K_M | Q8_0 | FP8 | INT4 | ...
    size_bytes      INTEGER NOT NULL,
    gguf_meta_json  TEXT,              -- n_layers, n_kv_heads, head_dim, chat_template_hash
    local_path      TEXT,              -- NULL until fetched
    sha256          TEXT,
    fetched_at      TEXT
);

CREATE TABLE configs (
    id                  TEXT PRIMARY KEY, -- SHA-256 of canonical config tuple
    hardware_profile_id TEXT NOT NULL REFERENCES hardware_profiles(id),
    model_id            TEXT NOT NULL REFERENCES models(id),
    artifact_id         TEXT NOT NULL REFERENCES model_artifacts(id),
    device              TEXT NOT NULL,    -- cpu | gpu:nvidia | gpu:intel | npu:intel
    backend             TEXT NOT NULL,    -- llama.cpp | openvino | vllm | ollama
    backend_image_digest TEXT NOT NULL,
    context_size        INTEGER NOT NULL,
    runtime_params_json TEXT NOT NULL,    -- kv_cache_type, flash_attn, threads, ngl, sampling
    chat_template_hash  TEXT,
    exec_mode           TEXT NOT NULL DEFAULT 'staged', -- staged | brute_force
    stage               INTEGER NOT NULL DEFAULT 0, -- 0=preflight, 1=L1, 2=L2, 3=L3
    status              TEXT NOT NULL,    -- queued | fetching | running | passed_l1 | passed_l2 | completed | disqualified | pruned | skipped | paused | error
    skip_or_fail_reason TEXT,
    priority            INTEGER NOT NULL DEFAULT 100,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL
);

CREATE TABLE tasks (
    id              TEXT PRIMARY KEY,
    suite_name      TEXT NOT NULL,
    level           TEXT NOT NULL,     -- L1 | L2 | L3
    category        TEXT NOT NULL,
    weight          INTEGER NOT NULL,
    timeout_secs    INTEGER NOT NULL,
    fixture_hash    TEXT NOT NULL,     -- SHA-256 of prompt + base repo + hidden tests
    fixture_path    TEXT NOT NULL
);

CREATE TABLE runs (
    id                  TEXT PRIMARY KEY,
    config_id           TEXT NOT NULL REFERENCES configs(id),
    task_id             TEXT NOT NULL REFERENCES tasks(id),
    repeat_idx          INTEGER NOT NULL,
    opencode_version    TEXT NOT NULL,
    opencode_sha256     TEXT NOT NULL,
    status              TEXT NOT NULL, -- queued | running | completed | timeout | loop_abort | turn_limit | error | interrupted | cancelled
    started_at          TEXT,
    finished_at         TEXT,
    wall_secs           REAL,
    model_load_secs     REAL,
    npu_compile_secs    REAL,
    -- Aggregated performance
    ttft_p50_ms         REAL,
    prefill_tok_s       REAL,
    decode_tok_s        REAL,
    total_input_tokens  INTEGER,
    total_output_tokens INTEGER,
    total_reason_tokens INTEGER,
    total_requests      INTEGER,
    -- Agent reliability
    total_tool_calls    INTEGER,
    valid_tool_calls    INTEGER,
    malformed_tool_calls INTEGER,
    failed_edits        INTEGER,
    repeated_cmd_loops  INTEGER,
    context_compactions INTEGER,
    -- Hardware telemetry
    peak_ram_gib        REAL,
    peak_vram_gib       REAL,
    peak_inf_rss_gib    REAL,
    swap_delta_bytes    INTEGER,
    energy_wh           REAL,
    -- Evaluation outcome
    patch_apply_ok      INTEGER,
    compiled            INTEGER,
    fail_to_pass_ok     INTEGER,
    fail_to_pass_total  INTEGER,
    pass_to_pass_ok     INTEGER,
    pass_to_pass_total  INTEGER,
    unrelated_files     INTEGER,
    passed              INTEGER,       -- 0 or 1 (strict acceptance)
    inf_log_start_offset INTEGER,      -- Uncompressed byte offset into configs/<config_id>/inference.log(.zst)
    inf_log_end_offset  INTEGER,
    logs_compressed     INTEGER NOT NULL DEFAULT 0, -- 1 after post-run zstd compression
    artifact_bytes      INTEGER,       -- Compressed disk footprint of runs/<run_id>/
    artifact_dir        TEXT,
    UNIQUE(config_id, task_id, repeat_idx)
);

CREATE TABLE llm_requests (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              TEXT NOT NULL REFERENCES runs(id),
    seq_idx             INTEGER NOT NULL,
    started_at_ms       INTEGER NOT NULL,
    ttft_ms             REAL,
    duration_ms         REAL,
    http_status         INTEGER,
    prompt_tokens       INTEGER,
    completion_tokens   INTEGER,
    reasoning_tokens    INTEGER,
    prefill_tok_s       REAL,
    decode_tok_s        REAL,
    tool_calls_count    INTEGER,
    malformed_tool_call INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX idx_configs_sched ON configs(status, stage, priority DESC, created_at);
CREATE INDEX idx_runs_config_status ON runs(config_id, status);
CREATE INDEX idx_llm_requests_run ON llm_requests(run_id, seq_idx);
```

### 4.11 Non-Blocking Queryability & Concurrency Model

`msc` MUST be able to query queue state and completed qualification results **at any time—including mid-run, mid-download, mid-hash, or when `msd` is stopped—with a <100 ms read SLA**:

1. **SQLite Reader/Writer Separation (`WAL`)**:
   - `msd` opens **one dedicated writer connection** (behind a bounded command channel) for all mutations, keeping every write transaction `<5 ms` and **never** holding a DB lock across Docker calls, network IO, or model downloads.
   - IPC read handlers (`GET /v1/status`, `GET /v1/hopper/queue`, `GET /v1/leaderboard`, `GET /v1/runs`, `GET /v1/runs/{id}`) query a separate pool of **`SQLITE_OPEN_READ_ONLY` WAL connections** (`PRAGMA query_only=ON; PRAGMA busy_timeout=5000;`) via `tokio::task::spawn_blocking`. Readers never block on the writer or on each other.
2. **Lock-Free Live State Snapshot (`tokio::sync::watch<LiveSnapshot>`)**:
   - The serial runner, downloader, telemetry proxy, and 1 Hz sampler continuously publish an immutable `LiveSnapshot` containing the exact `ActivePhase`:
     - `Idle { idle_since }`
     - `Downloading { model_id, artifact_id, filename, bytes_done, bytes_total, bytes_per_sec }`
     - `VerifyingSha256 { artifact_id, bytes_done, bytes_total }`
     - `LoadingModel { config_id, device, elapsed_s }`
     - `RunningSandbox { run_id, config_id, task_id, repeat_idx, turn_idx, live_decode_tok_s, elapsed_s, timeout_s }`
     - `Evaluating { run_id, config_id, task_id, elapsed_s }`
     - `TearingDown { config_id, device }`
   - `GET /v1/status` and `GET /v1/hopper/queue` read `LiveSnapshot` in O(1) microseconds without querying Docker or waiting for the serial worker loop to reach a safepoint.
3. **Task-Granular Incremental Persistence**:
   - Every completed `(config, task, repeat)` run writes its full metrics and evaluator outcome to `runs` immediately upon task completion (never buffered until a stage or campaign finishes).
   - Every LLM turn is written to `llm_requests` as soon as the SSE stream completes, enabling live inspection of an in-progress run (`msc inspect <active_run_id>`).
   - Newly added hopper models are inserted into `models` (`status = 'resolving'`) synchronously before returning from `msc add`, so an immediate `msc queue list` always sees them.
4. **Tokio Runtime Starvation Protection**:
   - All CPU-heavy or blocking work (30 GiB GGUF SHA-256 verification, `git diff`/`git apply`, SQLite queries, file copies) executes exclusively on `tokio::task::spawn_blocking`, keeping the async runtime free to serve `msc` IPC requests and stream SSE tokens through the Telemetry Proxy with sub-millisecond responsiveness.

### 4.12 Qualification Log Streaming & Persistence (Live + Historical)

Every qualification run emits logs across five distinct sources, all captured **live line-by-line** (never buffered until container exit) so `msc logs` works identically for **(a) live in-progress quals** and **(b) past completed/failed quals**:

1. **Tagged Log Sources**:
   - `msd`: lifecycle milestones (container start, model ready, timeout, patch apply, pass/fail).
   - `inference`: live stdout/stderr from `llama-server` (`bollard::container::logs(follow=true)`) persisted to `<data_root>/configs/<config_id>/inference.log` (so model-load OOMs or CUDA/Vulkan init failures *before* any task starts are always inspectable via `msc logs --config <config_id>`), with per-run byte-offset markers (`inf_log_start_offset`..`inf_log_end_offset`) and real-time forwarding into the active run's stream.
   - `agent`: OpenCode structured JSON stdout (`events.jsonl`) streamed live line-by-line.
   - `stderr`: OpenCode / sandbox stderr (`sandbox_stderr.log`) streamed live line-by-line.
   - `proxy`: per-turn OpenAI proxy summary lines (TTFT, prefill/decode tok/s, HTTP errors, malformed tool calls; full payloads stored in `proxy_trace.jsonl`).
   - `eval`: Independent Evaluator `evaluate.sh` stdout/stderr (`eval.log`) streamed live line-by-line.
2. **Unified Sequenced Log & Race-Free Historical-to-Live Handoff**:
   - `msd` appends every line to `<data_root>/runs/<run_id>/stream.jsonl` as `{ "seq": u64, "ts_ms": i64, "stream": "...", "text": "..." }` (flushed per line) while simultaneously publishing to an in-memory per-run `tokio::sync::broadcast::Sender<LogEvent>`.
   - When a client connects to `GET /v1/runs/{id}/logs?follow=true&after_seq=<n>&stream=...`:
     1. If the run is active, `msd` subscribes to the run's `broadcast` channel **first** (preventing missed lines).
     2. `msd` streams persisted lines from `stream.jsonl` with `seq > after_seq` (via `spawn_blocking`), tracking `last_sent_seq`.
     3. If the run is already finished (`completed`/`failed`/`timeout`/`error`), `msd` sends an `eof` event and closes immediately.
     4. If active and `follow=true`, `msd` drains live events from the broadcast receiver, skipping any `ev.seq <= last_sent_seq` (zero drops, zero duplicates), until `LogEvent::Eof { final_status }` arrives. Supports HTTP SSE `Last-Event-ID` for lossless reconnects.
3. **Offline Historical Access**:
   - When `msd` is stopped (idle), `msc logs <past_run_id>` (or `msc logs --config <config_id>`) reads `<data_root>/runs/<run_id>/stream.jsonl` (or `.zst` compressed archive via transparent `zstd` streaming decode) directly from disk without spawning `msd`.
4. **Runaway Output Protection**:
   - Each log drainer enforces a configurable per-stream cap (`max_log_bytes = 64 MiB`). Once reached, `msd` stops appending to disk (emitting a single `[msd] stream truncated at 64 MiB` sentinel) while continuing to drain Docker's stdout/stderr pipe so a chatty/looping container never deadlocks on a full pipe or fills `/home`.

### 4.13 Intelligent Storage Lifecycle & Automatic Disk Hygiene

Left unchecked, sweeping dozens of 20–40 GiB models across multiple quantizations and capturing raw agent traces will exhaust even large `/home` partitions. `msd` treats storage as a **strictly bounded, self-cleaning lifecycle** governed by four automatic policies:

1. **Budget-Bounded LRU Model Cache, Finalist Pinning & Artifact-Grouped Scheduling**:
   - Within the same stage/priority band, the scheduler groups configs sharing the same `artifact_id` back-to-back (e.g., `Q4_K_M` on `gpu:nvidia` -> `gpu:intel` -> `cpu`) so a model file is downloaded **once** and qualified across its target devices without re-download thrashing.
   - Completed model weights stay cached in `<data_root>/cache/models/` by default (`delete_models_on_complete = false`) up to the adaptive storage budget so Stage-4 finals, reruns, and context upgrades do not re-download tens of GiB unnecessarily. Orphaned incomplete `.part` downloads (`refcount == 0`) are always removed immediately.
   - `keep_top_n_models = 3` (configurable; `0` disables pinning) pins the top-N qualified models, all Pareto-frontier models, and all Stage-3 waiting finalist candidates (top `stage2_top_k`, within `stage2_leader_margin`, or `brute_force`) against background prefetch eviction, normal `msc gc --models`, and opt-in `delete_models_on_complete = true` eager deletion.
   - Users on tight disks may opt into `delete_models_on_complete = true` to immediately delete unreferenced non-pinned weights on completion (retaining `hf_repo`, `hf_commit_sha`, `sha256`, and `size_bytes` in SQLite for full auditability and on-demand re-fetch if ever re-queued), or reclaim on demand via `msc gc --models` (`--force-all-models` also deletes pinned unreferenced weights while still protecting active and in-flight downloads).
2. **Adaptive Cache Watermark & Incremental Pre-Download Eviction**:
   - Enforces two configurable limits in `config.toml`: `max_model_cache_gb = 0` (adaptive: `50%` of `(fs_avail + current_cache) - min_free_bytes` with no hardcoded upper ceiling, or an explicit GiB cap when `> 0`) and `min_free_disk_gb = 20` / `min_free_disk_pct = 10` (hard floor `15 GiB`).
   - Before every model download, if `current_cache + next_file_size > max_cache_bytes` OR `free_disk - next_file_size < min_free_bytes`, `msd` evicts **incrementally** one artifact at a time until budgets are satisfied, strictly in tier/priority/LRU order: orphaned `.part` downloads -> disqualified/unranked unreferenced models (LRU) -> non-pinned qualified unreferenced models (lowest score, then LRU) -> pinned unreferenced models (Foreground only, worst rank first) -> inactive referenced queued models (Foreground only, lowest priority first). Active, protected, in-flight, and `local` artifacts are never evicted; background `Prefetch` defers instead of evicting pinned or referenced models.
   - If a single model alone exceeds `max_cache_bytes`, `msd` evicts all other evictable cached models in Foreground mode and allows it iff `free_disk - next_file_size >= min_free_bytes`; otherwise marks the config `skipped:insufficient_disk` instead of filling the disk.
3. **Automatic Post-Run Log Compression (`zstd`)**:
   - While a run is active, logs append uncompressed for zero-latency live tailing (`msc logs -f`).
   - Immediately upon run completion (pass, fail, timeout, or error), a background `spawn_blocking` task compresses `stream.jsonl`, `events.jsonl`, `proxy_trace.jsonl`, `eval.log`, and `sandbox_stderr.log` to `*.zst` (`zstd` level 3: ~10–15× compression on JSONL), fsyncs, removes the uncompressed files, and records `logs_compressed = 1` + `artifact_bytes` in `runs`.
   - When a config's inference container is torn down and no further tasks remain for that config, `<data_root>/configs/<config_id>/inference.log` is compressed to `inference.log.zst`. `msc logs` transparently streams through `zstd::Decoder` (including skipping to `inf_log_start_offset` uncompressed bytes for per-run slices).
4. **Immediate Ephemeral Teardown & Bounded Trace Retention**:
   - An RAII cleanup guard tears down Sandbox/Evaluator containers (`force: true, v: true`) and recursively deletes `<data_root>/work/<run_id>/` (`repo`, `eval_repo`, `tmp`, `eval_tmp`, `home`, `proxy.sock`) after **every** run—even on timeout, error, or daemon `SIGTERM`.
   - Startup crash recovery sweeps any orphaned `<data_root>/work/*` directories and interrupted `*.part` model downloads.
   - Total raw run storage is capped by `max_runs_storage_gb = 10` (default): once exceeded, `msd` automatically prunes the oldest `proxy_trace.jsonl.zst` and `events.jsonl.zst` files while preserving SQLite metrics, `patch.diff`, and `eval.log.zst` indefinitely.

---

## 5. Scoring, Ranking & Leaderboard Specification

ModelSeek retains all raw unweighted metrics while computing clear, non-gameable rankings aligned with both accuracy-first selection and empirical productivity:

### 5.1 Qualification Gate
- **L1 Agent Functionality Gate**: Any configuration failing to achieve `L1_pass_rate >= 0.95` (or failing >=2 L1 tasks in Stage 1) is flagged **`DISQUALIFIED`**. Disqualified configurations are displayed in a separate lower section of the leaderboard and can never outrank a qualified configuration regardless of `tok/s`.

### 5.2 Core Metrics (Per Configuration)
All time, token, and energy denominators **include failed and timed-out attempts** so fast, unreliable models cannot game productivity:

- **Suite-Normalized Weighted Accuracy** (`weighted_score_norm` — official primary rank metric):
  $$\text{weighted\_score\_norm} = \frac{\sum_{t \in \text{suite}} w(t) \cdot \overline{\text{pass}}(t)}{\sum_{t \in \text{suite}} w(t)}, \quad w(\text{L1})=1,\; w(\text{L2})=3,\; w(\text{L3})=5$$
  where $\overline{\text{pass}}(t) \in [0, 1]$ is the mean pass rate of task $t$ across its repetitions (`0` if $t$ was not yet attempted or was pruned). Normalizing against the **full target suite weight** ensures a Stage-1-only model (`8/8 L1`) can never outrank a Stage-3 finalist that solved hard L3 tasks; in-progress configs are tagged `*`.
- **Attempted Weighted Accuracy** (`attempted_weighted_pass_rate`): same formula over attempted tasks only (used within Stage 2 screening to compare models that have all finished L1+L2).
- **Per-Level & Unweighted Accuracy**: raw pass fractions shown explicitly for `L1`, `L2`, and `L3` (`l3_pass_rate` prevents trivial-task dominance).
- **Throughput**: median `decode_tok_s` and median `prefill_tok_s` across all LLM requests in the configuration's runs.
- **Weighted Productivity** (`weighted_pts_per_hr`):
  $$\text{weighted\_pts\_per\_hr} = \frac{3600 \times \sum_{r} w(r) \cdot \mathbb{I}[\text{passed}(r)]}{\sum_{r} T_{\text{wall}}(r)}$$
- **Efficiency**: `tokens_per_success = total_output_tokens / N_passed`, `wh_per_success = total_energy_wh / N_passed`.

### 5.3 Ranking Order & Views
1. **Default Leaderboard Sort (Accuracy -> Speed)**:
   `(l1_gate_passed DESC, weighted_score_norm DESC, l3_pass_rate DESC, decode_tok_s DESC)`
2. **Productivity Sort (`--sort productivity`)**:
   `(l1_gate_passed DESC, weighted_pts_per_hr DESC, weighted_score_norm DESC)`
3. **Pareto Frontier Marker (`★`)**:
   A qualified configuration receives `★` if no other qualified configuration simultaneously achieves `>= weighted_score_norm` AND `>= decode_tok_s` (with at least one strictly greater). This makes "highest accuracy" vs. "best fast interactive model" immediately obvious.
4. **Quantization Cliff View (`msc report quant-cliff <model>`)**:
   Groups one model across `(Q3, Q4, Q5, Q6, Q8)` on identical hardware, plotting: Accuracy %, Tool-Call Validity %, Decode `tok/s`, and **Tokens/Success**—automatically flagging the cliff where heavier quantization becomes slower in practice due to retry loops.

---

## 6. `msc` CLI Client & IPC Design

### 6.1 IPC Protocol (`msd.sock`)
- Transport: Unix domain socket `$XDG_RUNTIME_DIR/modelseek/msd.sock` (`chmod 0600`).
- Protocol: HTTP/1.1 with JSON request/response bodies + **Server-Sent Events (`text/event-stream`)** on `/v1/events` for live progress streaming (`msc watch`).
- Key Endpoints:
  - `GET /v1/health`, `GET /v1/status`, `POST /v1/daemon/stop`
  - `GET /v1/hw`, `POST /v1/hw/refresh`
  - `POST /v1/hopper/models`, `GET /v1/hopper/queue`, `PATCH /v1/hopper/models/{id}` (pause/resume/priority/drop)
  - `POST /v1/runs/control` (start/pause/resume/cancel/mode)
  - `GET /v1/suites`, `POST /v1/suites`, `POST /v1/suites/validate`
  - `GET /v1/leaderboard`, `GET /v1/reports/quant-cliff/{model}`, `GET /v1/runs` (filterable by `config_id`, `model_id`, `status`, `level`), `GET /v1/runs/{id}`
  - `GET /v1/runs/{id}/logs` (`?stream=all|agent|stderr|proxy|eval|inference|msd&follow=true|false&after_seq=<n>&tail=<n>&raw=true|false`) — JSONL or SSE stream for live or past runs
  - `GET /v1/configs/{id}/logs` (`?follow=true|false&tail=<n>`) — inference container startup/runtime logs (incl. pre-run load/OOM failures)
  - `GET /v1/events` (SSE stream of stage transitions, live token/sec ticks, task pass/fail, download progress)
  - `POST /v1/gc`

### 6.2 `msc` Command Tree

| Command | Description |
| --- | --- |
| `msc hw [--refresh]` | Show detected CPU, discrete GPU, integrated GPU, NPU, RAM, Docker root free space, and enabled backends. |
| `msc add <model_spec> [flags]` | Throw one or more models into `msd`'s live hopper (auto-spawns `msd` if stopped). Flags: `--quant Q4_K_M,Q8_0`, `--hw gpu:nvidia,cpu,gpu:intel`, `--ctx 32768`, `--priority <n>`, `--brute-force`, `--no-start`. |
| `msc queue [list\|pause\|resume\|prioritize\|drop]` | Inspect (in exact scheduled execution order, incl. `resolving`/`fetching`/`queued`/`running` + `--all` for `skipped`/`pruned`/`disqualified`) or manipulate the live queue at any time. |
| `msc status` | Instant (<100 ms) non-blocking snapshot: live phase (downloading/loading/running/evaluating), active config/task/turn, live tok/s, queue counts, current champion, idle timer. |
| `msc watch` | Live streaming terminal view (via SSE) of current OpenCode step, TTFT/tok/s, pass/fail ticks, and hopper arrivals. |
| `msc leaderboard [flags]` | Ranked table of completed & in-progress quals (`--sort accuracy\|productivity\|speed`, `--hw`, `--level`, `--show-disqualified`, `--format table\|md\|json\|csv`). Works mid-qual and offline. |
| `msc runs [flags]` | Query individual completed, failed, or in-progress qual runs (`--model`, `--config`, `--status completed\|failed\|running`, `--level L1\|L2\|L3`, `--limit`). Works mid-qual and offline. |
| `msc report quant-cliff <model>` | Quantization degradation table (accuracy, tool validity, tok/s, tokens/success across quants). |
| `msc inspect <run_id>` | Detailed breakdown of any completed or in-progress run: config, diff summary, tool-call errors, per-request latency table, evaluator output. |
| `msc logs [<run_id>\|--active\|--config <id>] [flags]` | Query logs of any live or past (completed/failed) qual (`-f/--follow`, `--stream all\|agent\|stderr\|proxy\|eval\|inference\|msd`, `--tail <N>`, `--raw`). Works live via SSE and offline for past quals. |
| `msc suite [list\|add <dir>\|validate]` | Manage built-in L1/L2 and external L3 task packs; validate fixtures against reference patches. |
| `msc gc [--models] [--runs-older-than 30d]` | Reclaim cached model weights and old raw traces while retaining SQLite summary metrics. |
| `msc daemon [status\|stop\|logs]` | Inspect daemon PID/idle countdown, request clean stop, or tail `msd.log`. |

### 6.3 End-to-End User Experience Transcript

```bash
# 1. Inspect host hardware & disk preflight (auto-spawns msd silently)
$ msc hw
Host: workstation (Ubuntu 24.04 LTS) | RAM: 64 GiB | Data: ~/.local/share/modelseek (500 GiB free)
Targets:
  cpu         Generic 24-Core x86_64 CPU (24c)    [ready: llama.cpp]
  gpu:nvidia  Discrete NVIDIA GPU (32 GiB)        [ready: llama.cpp]
  gpu:intel   Integrated Intel GPU (/dev/dri)     [ready: llama.cpp]
  npu:intel   Integrated Intel NPU (/dev/accel0)  [phase 2: openvino]

# 2. Seed the hopper with initial models (staged elimination default)
$ msc add Qwen/Qwen3-Coder-30B-A3B-Instruct deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct \
    --quant Q4_K_M,Q6_K,Q8_0
Added 2 models -> resolving HF artifacts -> 14 feasible configs queued (4 skipped: vram_oom).
msd is running serially (staged mode). Run `msc watch` to follow progress.

# 3. 20 minutes later, while msd is mid-qualification, user finds a new model and throws it in:
$ msc add mistralai/Devstral-Small-2505 --quant Q4_K_M,Q8_0 --priority high
Added mistralai/Devstral-Small-2505 -> 5 feasible configs queued (Stage-1-First priority).
Will begin after active task (Qwen3-Coder-30B Q4_K_M gpu:nvidia / B04-lru-cache) finishes.

# 4. Check live leaderboard anytime (even mid-campaign; total suite weight = 8*1 + 12*3 + 8*5 = 84)
$ msc leaderboard
RANK  PARETO  CONFIG                            L1    L2     L3    W-SCORE  DEC t/s  PRE t/s  PTS/HR  VRAM/RAM
   1  ★       Qwen3-Coder-30B Q6_K gpu:nvidia   8/8  11/12  6/8     84.5%     94.2     1840    28.4    26.8 GiB
   2  ★       Qwen3-Coder-30B Q4_K_M gpu:nvidia 8/8  10/12  5/8     75.0%    128.6     2150    31.2    19.4 GiB
   3          Qwen3-Coder-30B Q4_K_M cpu        8/8  10/12  5/8     75.0%     24.1      162     9.8    21.0 GiB
   4          Devstral-Small  Q8_0 gpu:nvidia   8/8   9/12  ---     41.7%*    68.4     1420    22.1    25.4 GiB
   5          Qwen3-Coder-30B Q4_K_M gpu:intel  8/8   9/12  ---     41.7%*    31.5      290    12.6    20.8 GiB
--- DISQUALIFIED (Failed L1 Gate <95%) ---
   -          DeepSeek-V2-Lite Q4_K_M cpu       4/8   ---   ---      ---      41.0      310     ---    10.2 GiB
(* Stage 3 pending/in-progress; attempted L1+L2 weighted pass rate = 79.5%)
```

---

## 7. Rust Implementation Stack & Phased Roadmap

### 7.1 Crate Stack (Rust Stable)
- **Async Runtime & HTTP/IPC**: `tokio`, `axum`, `hyper`, `hyperlocal` (Unix domain socket), `reqwest` (rustls, streaming HF downloads + SSE client).
- **Docker Control**: `bollard` (typed Docker Engine API over `/var/run/docker.sock`).
- **Persistence**: `rusqlite` (bundled SQLite with `WAL` + migrations) or `sqlx` (`sqlite`).
- **CLI & Rendering**: `clap` (derive), `comfy-table`, `indicatif`, `serde`, `serde_json`, `toml`.
- **Hardware & System**: `nvml-wrapper`, `sysinfo`, `nix` (`flock`, `setsid`, `statvfs`), `sha2`, `hex`, `zstd`.
- **Observability**: `tracing`, `tracing-subscriber` (structured file logs in `<data_root>/logs/msd.log`).

### 7.2 Phased Delivery Milestones

| Phase | Scope | Exit Criteria |
| --- | --- | --- |
| **Phase 1a: Core Skeleton & Harness** | Cargo workspace (`ms-core`/`msd`/`msc`), SQLite WAL schema, auto-spawn + flock + idle timeout, Unix IPC + SSE, Docker sandbox/evaluator containers, pinned OpenCode loader, in-process OpenAI telemetry proxy, built-in **L1 suite (A01–A08)**. | Mock/tiny GGUF model completes full L1 run inside isolated containers; proxy records exact TTFT/tok/s; evaluator grades patch independently. |
| **Phase 1b: Full MVP (`cpu` + `gpu:nvidia` + `gpu:intel`)** | Hardware prober, HF GGUF resolver + between-run downloader, `LlamaCppAdapter` (CPU + CUDA + Vulkan), live Hopper (`msc add` mid-run), staged progressive elimination + fail-fast L1 + `--brute-force`, built-in **L2 suite (B01–B12)**, `msc leaderboard` / `watch` / `report quant-cliff`, 1Hz telemetry sampler (NVML + `/proc` + RAPL). | One real candidate model qualified end-to-end across CPU, NVIDIA CUDA GPU, and Intel Vulkan iGPU; live mid-run `msc add` verified; clean VRAM release between runs; `msc leaderboard` renders ranked Pareto table. |
| **Phase 2a: Intel NPU Unlock** | `OpenVinoAdapter` (`/dev/accel/accel0` + render GID + persistent NPU compile cache), OpenVINO IR artifact resolution (and optional containerized `optimum-cli` export). | Candidate model qualified on `npu:intel` and ranked alongside CPU/dGPU/iGPU with `npu_compile_secs` and `energy_wh`. |
| **Phase 2b: High-Throughput NVIDIA & Ecosystem** | `VllmAdapter` (CUDA NVFP4, FP8, AWQ, GPTQ, direct safetensors), `OllamaAdapter`, external **L3** repo pack runner + positive-control fixture validator. | Side-by-side comparison of `vllm` (FP8/NVFP4) vs `llama.cpp` (GGUF) on NVIDIA GPUs and real external L3 repositories. |
| **Phase 3: Advanced Experiments** | Experiment 5 (concurrent Rust compile background load generator measuring NPU vs CPU workflow productivity), optional multi-device `SlotScheduler` parallelism. | Quantifies real-world concurrent build + inference productivity. |

### 7.3 Verification Strategy
1. **Unit Tests (`ms-core`, `msd`)**: Ranking comparator & Pareto frontier edge cases, L1 fail-fast & Stage 2 pruning state machine, GGUF memory estimator, SSE chunk parser & tool-call error detector, SQLite crash-recovery transitions.
2. **Integration Tests (Mock Inference Server)**: Spin up an in-process deterministic mock OpenAI server returning canned SSE streams & tool calls; verify proxy metrics accuracy, loop-abort trigger, sandbox network isolation (confirm sandbox cannot reach external IPs), and hidden-test evaluator isolation (confirm sandbox cannot see `/hidden`).
3. **Host Hardware Smoke Qualification**: Run a tiny GGUF model (e.g., `Qwen2.5-Coder-1.5B-Instruct-GGUF:Q4_K_M`) through `msc add` across all 3 MVP targets (`cpu`, `gpu:nvidia`, `gpu:intel`), injecting a second model mid-run via `msc add`, verifying serial execution, clean container/VRAM teardown, crash restart recovery, and idle auto-shutdown.
