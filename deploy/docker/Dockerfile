# syntax=docker/dockerfile:1
#
# llamactl worker: llama.cpp (CUDA, router mode) managed headlessly by llamactl.
#
# One image serves the whole fleet: CPU code is built for every x86-64 level and loaded at
# run time, and CUDA kernels are built for CUDA_ARCHS, so list every GPU generation you run.
# Bump LLAMA_CPP_COMMIT and the llamactl version together, and only after testing them together.

ARG CUDA_VERSION=12.8.1
ARG UBUNTU=ubuntu24.04

# ---- Build: llama.cpp with the router (LLAMA_SUBPROCESS) and loadable backends ----------
FROM nvidia/cuda:${CUDA_VERSION}-devel-${UBUNTU} AS build

ARG LLAMA_CPP_REPO=https://github.com/ggml-org/llama.cpp
ARG LLAMA_CPP_COMMIT=5fc4f3c
# Compute capabilities: 75 Turing, 80 A100, 86 RTX 30xx/A-series, 89 RTX 40xx/L4/L40,
# 90 H100, 120 RTX 50xx. More architectures = a longer build and a bigger image.
ARG CUDA_ARCHS="86;89"

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git cmake build-essential libssl-dev \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --filter=blob:none "${LLAMA_CPP_REPO}" /src/llama.cpp \
    && git -C /src/llama.cpp checkout "${LLAMA_CPP_COMMIT}"

# GGML_NATIVE=OFF: never tune for the build machine's CPU or probe for a GPU (there is none
# during `docker build`). GGML_BACKEND_DL + CPU_ALL_VARIANTS: one binary picks the best CPU
# code on each host. --allow-shlib-undefined: libcuda.so.1 comes from the host driver at run time.
RUN cmake -S /src/llama.cpp -B /src/llama.cpp/build \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DLLAMA_SUBPROCESS=ON \
        -DGGML_NATIVE=OFF \
        -DGGML_BACKEND_DL=ON \
        -DGGML_CPU_ALL_VARIANTS=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
        -DLLAMA_CURL=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    && cmake --build /src/llama.cpp/build -j"$(nproc)"

# Executables and every shared library side by side: the loadable backends are found next to
# llama-server, and LD_LIBRARY_PATH (below) covers libllama / libggml.
RUN mkdir -p /opt/llama.cpp/bin \
    && cp -a /src/llama.cpp/build/bin/. /opt/llama.cpp/bin/ \
    && find /src/llama.cpp/build -name "*.so*" -exec cp -an {} /opt/llama.cpp/bin/ \;

# ---- Runtime -------------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-runtime-${UBUNTU}

# llamactl from PyPI by default; a wheel placed in wheels/ (see build-wheel.sh) wins, which is
# how an unreleased llamactl gets into the image.
ARG LLAMACTL_SPEC=llama-tui

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl python3 python3-venv tini \
    && rm -rf /var/lib/apt/lists/*

COPY wheels/ /tmp/wheels/
RUN python3 -m venv /opt/llamactl \
    && if ls /tmp/wheels/*.whl >/dev/null 2>&1; then \
           /opt/llamactl/bin/pip install --no-cache-dir /tmp/wheels/*.whl; \
       else \
           /opt/llamactl/bin/pip install --no-cache-dir "${LLAMACTL_SPEC}"; \
       fi \
    && rm -rf /tmp/wheels

COPY --from=build /opt/llama.cpp/bin /opt/llama.cpp/bin

ENV PATH=/opt/llamactl/bin:$PATH \
    LD_LIBRARY_PATH=/opt/llama.cpp/bin \
    LLAMACTL_HOME=/data/llamactl \
    BIN_DIR=/opt/llama.cpp/bin \
    MODELS_DIR=/models \
    MANIFEST=/etc/llamactl/models.toml \
    GATEWAY_PORT=11434

# Fail the build, not the first boot, when a library did not make it into the image.
RUN ! ldd /opt/llama.cpp/bin/llama-server | grep "not found" \
    && llamactl --help >/dev/null

COPY --chmod=755 entrypoint.sh /usr/local/bin/entrypoint.sh

VOLUME ["/models", "/data/llamactl"]
EXPOSE 11434

# /health needs no API key. The long start period covers a first boot that downloads models.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15m --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${GATEWAY_PORT}/health" >/dev/null || exit 1

STOPSIGNAL SIGTERM
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
CMD ["serve"]
