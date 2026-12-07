# Since 13.3.0 there is an official devel image — use it directly as the base
# (ships nvcc + all CUDA headers/libs incl. curand; no extra apt fetching needed).
# g++-14 is mandatory: the Ubuntu 24.04 default gcc-13 does not support C++23.
FROM nvidia/cuda:13.5.0-devel-ubuntu24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    g++-14 cmake ninja-build ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ENV CUDACXX=/usr/local/cuda/bin/nvcc
ENV CUDAHOSTCXX=g++-14
ENV CXX=g++-14
ENV CC=gcc-14

# Security: do NOT run as root. Run numerically as the host UID/GID (1000) — needs no
# passwd entry (Ubuntu 24.04 already assigns UID 1000 to 'ubuntu') and ensures that files
# written into the mounted /workspace belong to the host user (no more root-owned build/).
# Clean-host principle. UID/GID overridable via build-arg; HOME=/tmp is writable.
ARG UID=1000
ARG GID=1000
ENV HOME=/tmp
USER ${UID}:${GID}

WORKDIR /workspace
