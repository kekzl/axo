# cllm — Neuromorphes kontinuierlich lernendes Hirn

SNN in C++23/CUDA, lernt unüberwacht via STDP. Läuft auf RTX 5090 (sm_120, CUDA 13.3).

## Build & Test (im Container)
    docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build -j && ctest --test-dir build --output-on-failure"

## Experiment laufen lassen
    docker compose run --rm build ./build/cllm --phase 1

## Visualisieren
    docker compose run --rm viz python viz/plot_raster.py
