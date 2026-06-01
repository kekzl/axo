# Design: Drittes Areal / verstecktes Areal — XOR (Phase E)

**Datum:** 2026-06-02
**Status:** Genehmigt (Design), bereit für Plan
**Vorgänger:** Phasen A/B/C/D auf `main`. Phase E gibt dem Hirn **Tiefe** — ein verstecktes Areal — und beweist seinen Nutzen an einer nachweislich nicht-linear separierbaren Aufgabe.

## 1. Ziel

Zeigen, dass ein **zweischichtiges Hirn** (verstecktes Areal + Motor-Areal) eine Aufgabe löst, die eine **einzelne Schicht beweisbar nicht** lösen kann. Damit erhält das Hirn die Fähigkeit, nicht-linear separierbare Funktionen und Zwischenrepräsentationen zu lernen — ohne Backpropagation, durch Komposition der zwei bereits bewiesenen Mechanismen (STDP-Selbstorganisation + R-STDP-Readout).

## 2. Aufgabe: XOR (erzwingt Tiefe)

- Zwei Merkmale A, B mit je zwei Werten. Eingabe N=64 = vier Subpopulationen `[A0 | A1 | B0 | B1]` (je 16 Neuronen).
- Kombination (a,b) ∈ {0,1}² aktiviert `A_a` + `B_b` (immer 2 Subpopulationen aktiv, kein Null-Fall).
- **Korrekte Aktion = a XOR b** (Aktion 1 wenn genau eines „1").
- Belohnung sofort pro Trial: +1 wenn Aktion == XOR, sonst −1 (wie Phase A).

**Warum das Tiefe erzwingt:** Ein linearer Readout sieht `w[A_a] + w[B_b]`. Für XOR müssten die beiden „ungleich"-Fälle über beiden „gleich"-Fällen liegen — aber `(w[A0]+w[B1]) + (w[A1]+w[B0]) = (w[A0]+w[B0]) + (w[A1]+w[B1])` ist immer eine Identität. Eine Schicht **kann** XOR in dieser Kodierung nicht trennen.

## 3. Architektur — drittes Areal durch Stapeln (kein Core-Umbau)

Zwei bestehende `Network`-Instanzen über die vorhandene `step_with_pre_spikes`-Schnittstelle:

```
Eingabe → [net1: N=64 → H=16, STDP]  → Hidden-Spikes → [net2: H=16 → A=2, R-STDP] → Aktion
            verstecktes Areal,                            Motor-Areal,
            unüberwacht (Phase-C-Mechanismus)             belohnt (Phase-A-Mechanismus)
```

- **net1 (verstecktes Areal):** STDP + laterale Hemmung (WTA) + Normalisierung. Lernt unüberwacht, die 4 (überlappenden) Eingabe-Kombinationen auf distinkte Hidden-Neuronen aufzuteilen. Per WTA gewinnt pro Eingabe das am besten passende Hidden-Neuron (volle vs. halbe Übereinstimmung) → entwirrte, quasi-orthogonale Hidden-Repräsentation, in der XOR linear lesbar wird.
- **net2 (Motor-Areal):** R-STDP + Sofort-Belohnung auf der Hidden-Repräsentation (wie Phase A, jetzt linear lösbar).
- Pro Zeitschritt: Eingabe → net1 → `hidden = net1.post_spikes()` → `net2.step_with_pre_spikes(hidden)` → Motor.
- **Warm-up:** erst lernt nur das versteckte Areal (Selbstorganisation), dann beide gemeinsam — „erst wahrnehmen, dann handeln" (C-dann-A-Philosophie), stabilisiert das Lernen.

## 4. Der Beweis: Kontrolle vs. Tiefe

`run_phaseE` trainiert und vergleicht zwei Modelle auf derselben XOR-Aufgabe:
1. **Einschichtige Kontrolle** (N→A direkt, R-STDP) → Erwartung **~50% (Zufall)**.
2. **Zweischichtiges Hirn** (verstecktes Areal + Motor) → Erwartung **>90%**.

Der Kontrast ist das Ergebnis. Zusätzlich ein deterministischer **Greedy-Eval über alle 4 Kombinationen** (ohne Lernen) für beide.

## 5. Komponenten

| Modul | Verantwortung | Neu/wiederverwendet |
|---|---|---|
| SNN-Kern, STDP, R-STDP, Normalisierung, `step_with_pre_spikes` | alles | ✅ wiederverwendet, **keine Core-Änderung** |
| `main.cu` | `xor_obs(a,b)`-Encoder (4 Subpopulationen, inline), `run_phaseE()` (Kontrolle + zweischichtig + Evals); CLI `--phase E` | erweitert |

## 6. Erfolgskriterien

- Code: kompiliert, `--phase E` läuft in Sekunden, druckt beide Trefferquoten-Verläufe + beide Greedy-Evals (4/4); bestehende 8 Tests grün.
- Wissenschaftlich (nach Tuning): **einschichtig bleibt ~50% (≤ ~75%, scheitert klar), zweischichtig erreicht >90% bzw. 4/4** im Greedy-Eval. Der Kontrast ist der Beweis für den Nutzen des dritten Areals.

## 7. Bewusst draußen (YAGNI)

- Kein Backpropagation, keine Fehler-Rückführung durch das versteckte Areal (Kreditzuweisung läuft über unüberwachte Selbstorganisation + lokalen Reward-Readout).
- Keine tieferen Stapel (>1 verstecktes Areal), keine 2D-/Sequenz-Aufgaben.

## 8. Risiken

- **Konjunktive Entwirrung:** net1 muss die überlappenden Kombinationen trennen. Sollte über WTA (volle vs. halbe Übereinstimmung) klappen; Schwelle/Hemmung/H sind der Tuning-Fokus. Falls H zu klein → Kombinationen kollidieren; H=16 für 4 Kombinationen ist großzügig.
- **Gleichzeitiges Lernen:** Readout auf sich noch änderndem Hidden = bewegtes Ziel. Mitigation: Warm-up (Hidden zuerst), dann gemeinsam.
- Falls die zweischichtige Variante trotz Tuning nicht klar über die Kontrolle kommt: ehrlich als Befund festhalten (motiviert überwachteres Hidden-Lernen).
