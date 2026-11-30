# Fallback Vulkan llama-server image with fresh Mesa Intel ANV Vulkan ICD
# for Intel integrated GPUs (/dev/dri/renderD*) when upstream
# ghcr.io/ggml-org/llama.cpp:server-vulkan lacks recent Intel Mesa ICD support.
#
# Build:
#   docker build -f docker/llama-vulkan.Dockerfile -t modelseek/llama-vulkan:v1 .

FROM ghcr.io/ggml-org/llama.cpp:server-vulkan AS upstream

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgomp1 \
        libvulkan1 \
        mesa-vulkan-drivers \
        vulkan-tools \
    && rm -rf /var/lib/apt/lists/*

COPY --from=upstream /app /app
ENV LD_LIBRARY_PATH=/app
WORKDIR /app
ENTRYPOINT ["/app/llama-server"]
