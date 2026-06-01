# cllm — Neuromorphes kontinuierlich lernendes Hirn

SNN in C++23/CUDA, lernt unüberwacht via STDP. Läuft auf RTX 5090 (sm_120, CUDA 13.3).

## Build & Test (im Container)
    docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build -j && ctest --test-dir build --output-on-failure"

## Experiment laufen lassen
    docker compose run --rm build ./build/cllm --phase 1

## Visualisieren
    docker compose run --rm viz bash -c "pip install -q -r viz/requirements.txt && python viz/plot_raster.py"

## Phase C: Selbstorganisation (synthetische Muster) — validiert
Kein externer Datensatz nötig, Lauf in Sekunden.
1. Lauf:     docker compose run --rm build ./build/cllm --phase C
2. Heatmap:  docker compose run --rm viz bash -c "pip install -q -r viz/requirements.txt && python viz/plot_selectivity.py selectivity_phaseC.bin viz/out/selectivity.png"

Ergebnis: das Netz organisiert seine Neuronen von selbst so, dass jedes der 6 Muster
durch eigene, selektive Neuronen repräsentiert wird — `patterns_covered = 6/6`,
`mean_selectivity ≈ 0.98`. Das ist der validierte Beweis, dass das Hirn aus einem
rohen Spike-Strom unüberwacht Struktur bildet. Diese stabilisierten Lernparameter
(laterale Hemmung + Gewichts-Normalisierung) gehen in Phase A (agentisch, R-STDP).

## Phase 3: unüberwachtes MNIST-Lernen (Infrastruktur, Tuning offen)
1. MNIST nach `data/` legen (train-images-idx3-ubyte, train-labels-idx1-ubyte).
2. Training:    docker compose run --rm build ./build/cllm --phase 3
3. Felder:      docker compose run --rm viz bash -c "pip install -q -r viz/requirements.txt && python viz/plot_receptive_fields.py weights_phase3.bin viz/out/receptive_fields.png"
4. Genauigkeit: docker compose run --rm build ./build/cllm --phase 3-eval

Status: Pipeline läuft vollständig, aber Ziffernselektivität braucht noch Hyperparameter-
Tuning (vgl. Phase C, wo die Lerndynamik auf kontrollierten Mustern sauber stabilisiert
wurde). Aktuell Klassifikationsgenauigkeit auf Zufallsniveau — bewusst nicht weiter
getunt, da der Fokus auf der agentischen Richtung (Phase A) liegt.
