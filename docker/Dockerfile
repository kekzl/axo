# NVIDIA hat (Stand Phase 0) kein fertiges 13.3-Image; daher 13.2.1-devel als
# Basis (bringt das CUDA-apt-Repo mit) und das 13.3-Toolkit per apt nachinstallieren.
# g++-14 ist zwingend: Ubuntu-24.04-Standard gcc-13 trägt C++23 nicht.
FROM nvidia/cuda:13.2.1-devel-ubuntu24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    cuda-nvcc-13-3 cuda-cudart-dev-13-3 libcurand-dev-13-3 \
    g++-14 cmake ninja-build ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ENV PATH=/usr/local/cuda-13.3/bin:${PATH}
ENV CUDACXX=/usr/local/cuda-13.3/bin/nvcc
ENV CUDAHOSTCXX=g++-14
ENV CXX=g++-14
ENV CC=gcc-14

WORKDIR /workspace
