# cllm — Neuromorphes kontinuierlich lernendes Hirn

SNN in C++23/CUDA, lernt unüberwacht via STDP. Läuft auf RTX 5090 (sm_120, CUDA 13.3).

## Build & Test (im Container)
    docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build -j && ctest --test-dir build --output-on-failure"

## Experiment laufen lassen
    docker compose run --rm build ./build/cllm --phase 1

## Visualisieren
    docker compose run --rm viz python viz/plot_raster.py

## Phase 3: unüberwachtes MNIST-Lernen
1. MNIST nach `data/` legen (train-images-idx3-ubyte, train-labels-idx1-ubyte).
2. Training:    docker compose run --rm build ./build/cllm --phase 3
3. Felder:      docker compose run --rm viz python viz/plot_receptive_fields.py weights_phase3.bin viz/out/receptive_fields.png
4. Genauigkeit: docker compose run --rm build ./build/cllm --phase 3-eval

Erwartung: erkennbare ziffernartige Rezeptive Felder + Klassifikationsgenauigkeit deutlich über Zufall.
