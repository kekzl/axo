# Design: Selbstorganisation auf synthetischem Spike-Strom (Phase C)

**Datum:** 2026-06-01
**Status:** Genehmigt (Design), bereit für Plan
**Vorgänger:** Phase 0–3 (SNN-Kern) abgeschlossen und verifiziert. Phase C ist der Zwischenschritt vor Phase A (agentisch, R-STDP).

## 1. Ziel & Begründung

Beweisen, dass das spikende Hirn **aus einem kontrollierten Strom von selbst Struktur bildet** — Neuronen spezialisieren sich auf wiederkehrende Eingabemuster — und dabei **stabil** bleibt (keine Mittelwert-Kollaps, kein Rauschen). Kein Klassifikations-Framing, kein Bild-Benchmark, kein Handeln.

Der eigentliche Zweck ist methodisch: Bei MNIST war nicht die Aufgabe das Problem, sondern die **Lerndynamik** (alle Neuronen kollabierten zum Mittel, oder zu Rauschen). Phase C ist ein **kontrolliertes Testfeld mit bekannter Grundwahrheit** (genau K feste Muster) und **Iteration in Sekunden**, an dem sich STDP-Raten, laterale Hemmung, Homöostase und Gewichts-Normalisierung sauber einstellen lassen. Die so stabilisierten Parameter werden in Phase A übernommen.

## 2. Ansatz

- **Muster (Grundwahrheit):** K feste binäre Muster über N Eingabeneuronen. Vorgabe: N=64, K=6. Jedes Muster aktiviert eine disjunkte Gruppe von ~N/K Neuronen (klar trennbar — wenn das Hirn das nicht separiert, ist der Mechanismus kaputt; Überlappung ist eine spätere Verschärfung).
- **Strom:** Wiederholt wird (deterministisch pseudo-zufällig) eines der K Muster gewählt und per Poisson encodiert präsentiert (aktive Neuronen `on_hz`, inaktive `off_hz`), gefolgt von einer kurzen Ruhepause.
- **Netz:** N=64 → M=12 Ausgangsneuronen. Wiederverwendung des **unveränderten** SNN-Kerns (LIF, STDP, laterale Hemmung, Homöostase, Normalisierung). Klein genug für Sekunden-Läufe.
- **Lernen:** STDP wie in Phase 2/3, Normalisierung pro Präsentation.

## 3. Was gemessen wird (objektiv, nicht per Augenmaß)

Nach dem Training wird jedes der K Muster ohne Lernen präsentiert und die Spikes pro Ausgangsneuron gezählt → **Antwortmatrix** `responses[M][K]`.

- **patterns_covered:** Für jedes Neuron ist sein „bevorzugtes Muster" das argmax seiner Antworten. `patterns_covered` = Anzahl *verschiedener* Muster, die von ≥1 Neuron bevorzugt werden. **Ziel: K/K (= 6/6).**
- **mean_selectivity:** Mittel über Neuronen von `max(antworten) / sum(antworten)` (wie zugespitzt ist die Antwort). **Ziel: > 0.5** (deutlich über dem unselektiven Wert 1/K ≈ 0.17).
- **Stabilität:** Feuerraten in einem Band (Homöostase wirkt), Gewichte konvergieren.

Diese Kennzahlen sind das Erfolgskriterium und der Tuning-Kompass.

## 4. Komponenten

| Modul | Verantwortung | Neu/wiederverwendet |
|---|---|---|
| `patterns` (`patterns.h/.cpp`) | K feste Muster erzeugen, Muster→Eingaberaten | neu (host) |
| `selectivity` (`selectivity.h/.cpp`) | Antwortmatrix → `patterns_covered` + `mean_selectivity` (reine, testbare Funktion) | neu (host) |
| `main.cu` | `run_phaseC()`: Training + Analyse + Report; CLI `--phase C` | erweitert |
| SNN-Kern (`neuron/encoder/synapse/network`) | unverändert | wiederverwendet |
| `viz/plot_selectivity.py` (optional) | Heatmap der Antwortmatrix | neu |

## 5. Erfolgskriterien

- Code: kompiliert, `--phase C` läuft in **Sekunden**, gibt Antwortmatrix + `patterns_covered`/`mean_selectivity` aus; Unit-Tests grün.
- Wissenschaftlich (nach Tuning): **patterns_covered = 6/6** und **mean_selectivity > 0.5** auf dem disjunkten Muster-Satz. Feuerraten stabil.

## 6. Bewusst draußen (YAGNI)

- Kein Handeln, keine Belohnung, keine R-STDP (das ist Phase A).
- Kein MNIST, keine Bildverarbeitung.
- Keine überlappenden/verrauschten Muster im ersten Schritt (spätere Verschärfung).

## 7. Risiken

- **Lerndynamik-Tuning:** Selektivität entsteht nur bei passender Balance aus Hemmung, Homöostase, Normalisierung und STDP-Raten. Mitigation: genau dafür ist Phase C da — schnelle Iteration mit objektiver Kennzahl auf bekannter Grundwahrheit.
