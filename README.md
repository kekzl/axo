# cllm — Neuromorphes kontinuierlich lernendes Hirn

SNN in C++23/CUDA, lernt unüberwacht via STDP. Läuft auf RTX 5090 (sm_120, CUDA 13.3).

## Build & Test (im Container)
    docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build -j && ctest --test-dir build --output-on-failure"

## Experiment laufen lassen
    docker compose run --rm build ./build/cllm --phase 1

## Visualisieren
    docker compose run --rm viz bash -c "pip install -q -r viz/requirements.txt && python viz/plot_raster.py"

## Phase E: drittes Areal — XOR braucht Tiefe (Kleinhirn-Modell) — validiert
    docker compose run --rm build ./build/cllm --phase E
    docker compose run --rm build ./build/cllm --phase E-diag   # beweist: Hidden-Code separierbar

XOR ist mit einer Schicht beweisbar unlösbar. Lösung über das Marr-Albus-Kleinhirnmodell:
ein **festes spärliches spikendes Hidden-Areal** (Körnerzell-artige Zufalls-Konjunktionen)
expandiert die Eingabe nichtlinear, ein **überwachter Delta-Regel-Readout** (Purkinje-Zelle
mit Kletterfaser-Lehrsignal — lokal, kein Backprop) lernt darauf. Derselbe Readout auf der
Roh-Eingabe scheitert (2/4), auf dem Hidden-Code löst er XOR (**4/4**) — das isoliert den
Nutzen der Tiefe. Hinweis: Reines lokales STDP/R-STDP bildet nur Einzelmerkmal-Detektoren
und löst XOR NICHT (per `--phase E-diag` belegt); die Tiefe + ein Lehrsignal sind nötig.

## Phase A: Agent lernt aus Belohnung (R-STDP) — validiert
Assoziative Wahl: 4 Reize, 4 Aktionen, sofortige Belohnung. Lauf in Sekunden.
    docker compose run --rm build ./build/cllm --phase A

Ergebnis: gleitende Trefferquote steigt von ~25% (Zufall) auf ~99% — der Agent lernt
per reward-modulierter Plastizität (Eligibility-Traces + globales Dopamin-Signal d(t)),
die richtige Aktion je Reiz zu wählen. Zwei-Areal-Mini-Gehirn: sensorische Eingabe →
motorisches Areal (Winner-take-all), Lernen über das Belohnungssignal. Nächste Stufe:
verzögerte Belohnung (1D-Futtersuche).

## Phase B: 1D-Futtersuche mit verzögerter Belohnung (R-STDP) — validiert
    docker compose run --rm build ./build/cllm --phase B

Der Agent spürt seine Position auf einer Strecke (Futter in der Mitte), bewegt sich
links/rechts und bekommt die Belohnung erst am Futter. Über Eligibility-Traces verteilt
R-STDP die verzögerte Belohnung zurück auf die Schritte, die hinführten. Mit Lernraten-
Annealing stabil ~99% Erfolg, mittlere Schritte ~2.3 (Optimum ~2.0). Erster Schritt mit
temporalem Credit-Assignment; nächste Stufe: variable Futterposition / 2D.

## Phase D: variable Futterposition — Generalisierung (R-STDP) — validiert
    docker compose run --rm build ./build/cllm --phase D

Das Futter wechselt jede Episode. Der Agent nimmt Position UND Futter über zwei
place-cell-Populationen wahr und lernt die relationale Regel „bewege dich zum Futter".
Greedy-Eval über ALLE (Position×Futter)-Paare: **42/42 gelöst (100% Generalisierung)** —
das Hirn lernt eine Regel, nicht nur eine Abbildung.

Befund: Episodenweite Sparse-Belohnung scheitert hier (eine Zufallspolitik erreicht das
Futter ohnehin ~50% → kein Lerngradient). Erst **Reward-Shaping** (Sofort-Belohnung pro
Schritt: näher zum Futter = +1) gibt ein sauberes Signal. Klassisches RL-Prinzip,
sichtbar gemacht.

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
