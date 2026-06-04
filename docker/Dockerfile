# Seit 13.3.0 gibt es ein offizielles devel-Image — direkt als Basis nutzen
# (bringt nvcc + alle CUDA-Header/-Libs inkl. curand mit; kein apt-Nachzug mehr).
# g++-14 ist zwingend: Ubuntu-24.04-Standard gcc-13 trägt C++23 nicht.
FROM nvidia/cuda:13.3.0-devel-ubuntu24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    g++-14 cmake ninja-build ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ENV CUDACXX=/usr/local/cuda/bin/nvcc
ENV CUDAHOSTCXX=g++-14
ENV CXX=g++-14
ENV CC=gcc-14

# Security: NICHT als root laufen. Numerisch als Host-UID/GID (1000) laufen — braucht keinen
# passwd-Eintrag (Ubuntu 24.04 belegt UID 1000 schon mit 'ubuntu') und sorgt dafuer, dass ins
# gemountete /workspace geschriebene Dateien dem Host-User gehören (kein root-owned build/ mehr).
# Clean-Host-Prinzip. UID/GID via build-arg ueberschreibbar; HOME=/tmp ist schreibbar.
ARG UID=1000
ARG GID=1000
ENV HOME=/tmp
USER ${UID}:${GID}

WORKDIR /workspace
