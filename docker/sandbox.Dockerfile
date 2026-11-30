# ModelSeek Agent Sandbox & Independent Evaluator Image
#
# Built directly from the pinned official OpenCode release image (Alpine + musl)
# with std-only Rust, C/GCC, x86-64 binutils/gas, git, python3, and ms-bridge.
# Designed to run under: --network none --read-only --user <uid>:<gid>
#
# Build from repository root:
#   docker build -f docker/sandbox.Dockerfile -t modelseek/sandbox-dev:v1 .

FROM ghcr.io/anomalyco/opencode:2.4.3@sha256:e16d98088cf804b7a8f363458b668e9a2c9b9f2a5916750e92fe597b5fda8c01

RUN apk add --no-cache \
        bash \
        binutils \
        cargo \
        coreutils \
        diffutils \
        findutils \
        gcc \
        git \
        grep \
        make \
        musl-dev \
        python3 \
        rust \
        sed

# Build the tiny std-only TCP->UDS bridge natively against container musl libc
COPY crates/ms-bridge/src/main.rs /tmp/ms-bridge.rs
RUN rustc -O --edition 2024 /tmp/ms-bridge.rs -o /usr/local/bin/ms-bridge \
    && chmod 0755 /usr/local/bin/ms-bridge \
    && rm -f /tmp/ms-bridge.rs

# Verify pinned tools work out of the box
RUN opencode --version \
    && rustc --version \
    && cargo --version \
    && gcc --version | head -n 1 \
    && as --version | head -n 1

# Create mountpoints for read-only rootfs execution
RUN mkdir -p /workspace /hidden /run/ms /home/agent /tmp \
    && chmod 0777 /workspace /run/ms /home/agent /tmp

ENV CARGO_NET_OFFLINE=true \
    GIT_CONFIG_NOSYSTEM=1 \
    HOME=/home/agent \
    BUN_RUNTIME_TRANSPILER_CACHE_PATH=0

WORKDIR /workspace
ENTRYPOINT []
CMD ["/bin/sh"]
