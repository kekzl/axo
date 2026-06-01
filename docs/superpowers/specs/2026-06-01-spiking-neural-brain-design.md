# Design: Neuromorphes, kontinuierlich lernendes Hirn (SNN in C++/CUDA)

**Datum:** 2026-06-01
**Status:** Genehmigt (Design), bereit für Implementierungsplan
**Projektverzeichnis:** `/home/kekz/cllm`

## 1. Vision & Rahmen

Wir bauen einen **neuromorphen Simulator from scratch in C++/CUDA**: ein spikendes
neuronales Netz (SNN) mit lokaler synaptischer Plastizität (STDP), das aus einem
kontinuierlichen Eingabestrom lernt — **online, unüberwacht, ohne Backpropagation,
ohne Labels und ohne Trennung von Training und Betrieb**. Das Netz läuft und lernt
gleichzeitig, analog zur Funktionsweise eines Kortex.

Dieser Ansatz ist eine bewusste Abkehr vom LLM-/autoregressiven Paradigma. Lernen
passiert hier *physikalisch lokal*: Eine Synapse ändert sich nur abhängig vom
relativen Feuerzeitpunkt der beiden Neuronen, die sie verbindet — kein globaler Loss,
kein Gradient über das ganze Netz.

### Ehrliche Einordnung des Endziels

Das Fernziel ("agentisch / universell lernendes Hirn") ist offene Forschung — dorthin
gibt es keine erprobte Landkarte. Dieses Dokument verspricht das nicht. Es spezifiziert
ein **solides, bewiesenes Fundament**, das nachweislich selbst lernt, und einen
Fahrplan, der die Grenze von dort schrittweise Richtung Handeln und Allgemeinheit
schiebt. Der nahe Teil (bis Phase 3) ist reproduzierbar und auf der vorhandenen
Hardware baubar; der ferne Teil (Phase 5+) ist explizit als Forschung markiert.

## 2. Architektur des Kerns

| Komponente | Entscheidung | Begründung |
|---|---|---|
| Neuronenmodell | Leaky Integrate-and-Fire (LIF) | Einfach, GPU-freundlich, biologisch ausreichend. Izhikevich später optional. |
| Topologie | Eingabeschicht (Poisson-Spiketrains) → exzitatorische Schicht mit plastischen Synapsen + laterale Hemmung (Winner-take-all) | Bewährte Diehl & Cook (2015) Architektur; laterale Hemmung erzwingt Spezialisierung der Neuronen. |
| Lernregel | Trace-basiertes STDP | Jedes Neuron führt eine abklingende Spur seiner Spikes; Synapsenupdate nur aus Pre-/Post-Spuren → kein Speichern von Spike-Historien, ideal für GPU. Komplett lokal & online. |
| Homöostase | Adaptive Feuerschwellen pro Neuron | Verhindert, dass Neuronen verstummen oder dominieren; ohne dies lernt das Netz nicht stabil. |
| Simulationsart | Taktgetrieben (fester Zeitschritt `dt`) | Deutlich einfacher korrekt zu implementieren. Ereignisgetriebene Optimierung erst später. |

### Datenfluss (ein Zeitschritt)

1. **Eingabe-Encoding:** Sinnesreize (z.B. Pixelintensitäten) → Poisson-Spiketrains.
2. **Strom-Akkumulation:** Spikes der Vorschicht × Synapsengewichte → Eingangsstrom je Neuron (Matrix-Vektor-Kernel).
3. **Neuronen-Update:** Membranpotenzial integrieren, abklingen lassen, bei Schwelle Spike erzeugen & zurücksetzen.
4. **Laterale Hemmung:** feuernde Neuronen unterdrücken Nachbarn (WTA).
5. **Spuren-Update:** Pre-/Post-Spuren abklingen, bei Spike erhöhen.
6. **STDP-Update:** Synapsengewichte anhand der Spuren anpassen (lokal).
7. **Homöostase:** Schwellen langsam nachregeln.

## 3. Tech-Stack & Ausführung

- **Sprache:** C++23 Kern + CUDA-Kernels (`nvcc --std=c++23`, offiziell ab CUDA 13.3 für Host- und Device-Code). Neuronen-State, Synapsen-Matrix, STDP-Kernel und Inhibition vollständig selbst implementiert.
- **Build:** CMake + `nvcc`, vollständig in einem **Docker-Container**. Da NVIDIA noch kein fertiges `nvidia/cuda:13.3`-Image veröffentlicht hat, wird das **13.3-Toolkit per apt ins `13.2.1-devel`-Image installiert** (`cuda-nvcc-13-3`, `cuda-cudart-dev-13-3`, `libcurand-dev-13-3`). Als **Host-Compiler ist g++-14 nötig** — Ubuntu-24.04-Standard gcc-13 trägt C++23 nicht, nvcc fällt sonst still auf C++17 zurück. Kein CUDA/Compiler auf dem Host (Clean-Host-Philosophie). **In Phase 0 verifiziert:** `__cplusplus=202302` + Kernel auf der RTX 5090 lauffähig.
- **GPU:** RTX 5090 (32 GB, `sm_120`) via NVIDIA Container Toolkit in den Container durchgereicht.
- **Datenausgabe:** Der C++-Kern schreibt Spike- und Gewichtsdaten als einfache Binärdateien.
- **Visualisierung:** Separates, kleines **Python-Container-Skript** (matplotlib) erzeugt Spike-Raster und Rezeptive-Feld-Bilder. Strikt vom Kern getrennt.

### Modulgrenzen

- `neuron` — LIF-State und -Update. Kennt keine Synapsen.
- `synapse` — Gewichtsmatrix + STDP-Update. Kennt keine Eingabesemantik.
- `network` — verdrahtet Schichten, treibt den Zeitschritt-Loop.
- `encoder` — wandelt Rohdaten in Spiketrains. Austauschbar (verschiedene "Sinne").
- `io` — Dump von Spikes/Gewichten in Binärdateien.
- `viz/` (Python) — liest Dumps, erzeugt Bilder. Keine Abhängigkeit zum Kern.

Jedes Modul ist isoliert testbar und über eine schmale Schnittstelle angebunden.

## 4. Phasen-Fahrplan

| Phase | Inhalt | Ergebnis |
|---|---|---|
| **0 — Gerüst** | Docker + CUDA-Build, GPU-Sanity-Check, trivialer Kernel läuft auf der 5090. | Reproduzierbare Build-/Run-Umgebung. |
| **1 — Simulator-Kern** | LIF-Neuronen + statische Synapsen in CUDA, Poisson-Eingabe, Spike-Raster. *Noch kein Lernen.* | Korrekte, sichtbare Netzdynamik. |
| **2 — Plastizität** | Trace-basiertes STDP-Kernel + laterale Hemmung + Homöostase. | Synapsen verändern sich regelbasiert. |
| **3 — Erster Lern-Meilenstein** | Unüberwachtes Lernen einfacher synthetischer Muster → dann MNIST. | Rezeptive Felder organisieren sich sichtbar selbst. **Beweis: das Hirn lernt selbst.** |
| **4 — Continual-Test** | Klassen nacheinander im Strom einspeisen, Retention messen. | Nachweis: kein Catastrophic Forgetting. |
| **5+ — Richtung agentisch (offene Forschung)** | Reward-modulierte Plastizität (R-STDP) + winzige Umgebung, in der das Hirn handelt und aus Belohnung lernt. Danach skalieren (mehrere Areale, Neuromodulation, reichere Sinne). | Brücke zur agentischen Vision. |

**Scope dieses Specs:** konkret ausspezifiziert und gebaut wird **bis einschließlich
Phase 3**. Das ist ein in sich abgeschlossenes, vorzeigbares Ergebnis. Phasen 4 und 5+
sind als Richtung skizziert und bekommen bei Bedarf eigene Spec-/Plan-Zyklen.

## 5. Erfolgskriterien

- **Phase 1:** Spike-Raster zeigt plausible, stabile Feuerdynamik bei Poisson-Eingabe (keine Totstille, keine Sättigung).
- **Phase 2:** Synapsengewichte ändern sich nachvollziehbar gemäß STDP-Vorzeichenregel (kausale Paare verstärkt, antikausale geschwächt); Feuerraten bleiben durch Homöostase in einem Zielband.
- **Phase 3:** Rezeptive-Feld-Bilder zeigen gelernte Muster; per Neuron-Klassen-Zuordnung erreichbare Klassifikationsgenauigkeit auf MNIST deutlich über Zufall (Zielmarke wird im Implementierungsplan fixiert, Größenordnung Diehl & Cook ~80–90 % je nach Netzgröße).
- **Phase 4 (späterer Zyklus):** Retentionsmaß zeigt, dass früh gelernte Klassen nach Lernen neuer Klassen erhalten bleiben.

## 6. Bewusst ausgeschlossen (YAGNI, vorerst)

- Backpropagation / Surrogate-Gradient-Training.
- Ereignisgetriebene Simulation (erst nach korrektem taktgetriebenem Kern).
- Multi-GPU / verteiltes Training.
- Reichere Neuronenmodelle (Izhikevich, Multi-Kompartiment) vor funktionierendem LIF.
- Agentische Umgebung & R-STDP (Phase 5+, eigener Zyklus).

## 7. Risiken & offene Punkte

- **Stabilität der Lerndynamik:** SNN+STDP ist empfindlich gegenüber Hyperparametern (Lernraten, Abklingkonstanten, Schwellen). Mitigation: erst auf einfachen synthetischen Mustern stabilisieren, bevor MNIST.
- **Blackwell-Toolchain:** `sm_120` + C++23 brauchen CUDA 13.3 + g++-14 im Container. **Bereits empirisch verifiziert** (nvcc 13.3 via apt, `-ccbin g++-14 --std=c++23 -arch=sm_120` → `__cplusplus=202302`, Kernel lief auf der 5090). Sobald NVIDIA ein offizielles `nvidia/cuda:13.3`-Image veröffentlicht, kann das Dockerfile darauf vereinfacht werden.
- **Korrektheit ohne Referenz:** Schwer zu sehen, ob die Dynamik "richtig" ist. Mitigation: kleine Einheitentests pro Modul + Visualisierung von Anfang an.
