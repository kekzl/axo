# Design: 1D-Futtersuche mit verzögerter Belohnung (Phase B)

**Datum:** 2026-06-01
**Status:** Genehmigt (Design), bereit für Plan
**Vorgänger:** Phase A (assoziative Wahl, R-STDP) validiert (~99%). Phase B führt **verzögerte Belohnung** ein — das temporale Credit-Assignment-Problem in kleiner Dosis.

## 1. Ziel

Der Agent lernt, sich über mehrere Schritte zu einem Ziel zu bewegen, wobei die **Belohnung erst am Ziel** kommt. Beweist, dass R-STDP mit Eligibility-Traces eine Belohnung über eine kurze Aktionskette zurück auf die richtigen Entscheidungen verteilen kann. Erste positionsabhängige Politik.

## 2. Aufgabe: 1D-Futtersuche

- **Strecke** von L=7 Zellen (0…6), **Futter fest in der Mitte** (Zelle 3).
- Agent **startet zufällig** auf einer Zelle ≠ 3 und **spürt seine Position** (place-cell-Encoding: Position p → aktiver Block p der N Eingabeneuronen; wiederverwendet `make_patterns(N, L)`).
- **2 Aktionen:** 0 = links, 1 = rechts (2 Motor-Neuronen, WTA). Ränder werden geclampt.
- Pro Schritt: Position wahrnehmen (Präsentationsfenster) → Aktion wählen → bewegen.
- **Belohnung +1 erst beim Erreichen des Futters** (Episode endet, neuer zufälliger Start). **Timeout** nach `2L` Schritten → Belohnung −1.

**Verzögerung:** Die Eligibility-Spur wird am **Episodenstart** zurückgesetzt und akkumuliert über **alle Schritte der Episode**; am Episodenende schreibt `apply_reward(d)` sie reward-gated in die Gewichte. So wird die Belohnung über die Kette verteilt. Die korrekte Politik ist positionsabhängig: links der Mitte → rechts, rechts der Mitte → links.

## 3. Architektur — dasselbe Zwei-Areal-Hirn

place-cell-Eingabe (N=64) → motorisches Areal (A=2, WTA) → Bewegung. R-STDP + globales Dopamin wie Phase A (`set_rstdp_mode`/`apply_reward`/`clear_eligibility`). Neu nur die Umgebung.

## 4. Komponenten

| Modul | Verantwortung | Neu/wiederverwendet |
|---|---|---|
| SNN-Kern, R-STDP, `make_patterns`/`pattern_to_rates` | Hirn, Lernen, Positions-Encoder | ✅ wiederverwendet |
| `track` (`track.h/.cpp`) | 1D-Umgebung: Zustand + `track_step(action) → (pos, reward, done)`, Rand-Clamp, Futter-Check | neu (host, testbar) |
| `main.cu` | `run_phaseB()`: Episoden-Schleife + Metrik; CLI `--phase B` | erweitert |

## 5. Erfolgskriterien

- Code: kompiliert, `--phase B` läuft in Sekunden, druckt gleitende **Erfolgsquote** + **mittlere Schritte/Episode**; `track`-Unit-Test grün.
- Wissenschaftlich (nach Tuning): Erfolgsquote steigt klar über Zufall Richtung ~100%, **mittlere Schritte nähern sich dem Optimum ≈ 2.0** (mittlere Distanz zur Mitte bei zufälligem Start).

## 6. Bewusst draußen (YAGNI)

- Kein 2D, keine variable/zufällige Futterposition (erst feste Mitte).
- Keine Wertfunktion/TD-Learning (längere Horizonte = späteres Neuland).
- Kein Schritt-Penalty außer dem Timeout-Malus.

## 7. Risiken

- **Verzögerte Belohnung ist der Knackpunkt:** `elig_decay` muss zur Episodenlänge passen (zu schnell → frühe Schritte bekommen keinen Kredit; zu langsam → unspezifisch). Lernrate/Reward-Vorzeichen balancieren. Mitigation: sehr kurze Horizonte (max. Distanz 3), objektive Metrik, schnelle Iteration. Bei zähem Lernen ist ein „Reward auf alle Episoden-Eligibility"-Schema (statt nur letzter Schritt) bereits gewählt — dokumentieren, falls es nicht reicht.
