# Design: 1D-Futtersuche mit variabler Futterposition (Phase D)

**Datum:** 2026-06-01
**Status:** Genehmigt (Design), bereit für Plan
**Vorgänger:** Phase B (1D-Futtersuche, festes Futter) validiert (~99%, stabil via lr-Annealing). Phase D fordert **Generalisierung**: das Futter wechselt jede Episode.

## 1. Ziel

Der Agent lernt eine **relationale Politik** statt einer festen Abbildung: er nimmt seine eigene Position *und* die Futterposition wahr und bewegt sich zum Futter — egal wo es liegt. Beweist Generalisierung über alle (Position × Futter)-Kombinationen.

## 2. Aufgabe

- Strecke L=7, **Futter pro Episode zufällig** (Zelle ≠ Start), Agent startet zufällig.
- 2 Aktionen (0=links, 1=rechts), Ränder geclampt.
- Belohnung +1 am Futter (Episode endet), Timeout-Malus −1 nach `2L` Schritten.
- Korrekte Politik: Vorzeichen von (Futter − Position) → rechts wenn Futter rechts, sonst links.

## 3. Der Kern: kombinierte Wahrnehmung

Die Eingabe (N=64) wird in **zwei place-cell-Populationen** geteilt:

```
Eingabe = [ Neuronen 0..31:  eigene Position  | Neuronen 32..63:  Futterposition ]
            make_patterns(32, L)                make_patterns(32, L)
```

Beobachtungsraten = `pattern_to_rates(ps_pos, pos)` ++ `pattern_to_rates(ps_food, food)`.

Das motorische Areal (2 Neuronen, WTA) lernt aus diesen zwei Feldern die Richtung. **Machbarkeit:** Die Regel ist in dieser one-hot-artigen Repräsentation linear separierbar (`w_food[f] ≈ f`, `w_pos[p] ≈ −p` → Summe ∝ f − p), eine einzelne plastische Schicht kann sie repräsentieren; R-STDP + Annealing sollte sie finden.

## 4. Architektur — unverändertes Hirn

place-cell-Eingabe (N=64, geteilt) → 2 Motor-Neuronen (WTA) → Bewegung. R-STDP + Dopamin + lr-Annealing wie Phase B. Keine neuen Kernel/Module.

## 5. Komponenten

| Modul | Verantwortung | Neu/wiederverwendet |
|---|---|---|
| SNN-Kern, R-STDP, `track`, `make_patterns`/`pattern_to_rates` | alles | ✅ wiederverwendet (track unterstützt beliebige Futterzelle bereits) |
| `main.cu` | `run_phaseD()`: zwei place-cell-Populationen zusammensetzen, zufälliges Futter, Episoden-Schleife, Metrik + **Generalisierungs-Eval über alle (pos,food)-Paare**; CLI `--phase D` | erweitert |

## 6. Erfolgskriterien

- Code: kompiliert, `--phase D` läuft in Sekunden, druckt gleitende Erfolgsquote + avg-steps; bestehende Tests grün.
- Wissenschaftlich (nach Tuning): gleitende Erfolgsquote stabil hoch; **Generalisierungs-Eval** (greedy, ohne Lernen, über *alle* `L·(L−1)` Start/Futter-Paare) zeigt hohe Erfolgsquote; mittlere Schritte nähern sich dem Optimum (~2.67 = erwartete Distanz bei zufälligem Start/Futter auf L=7).

## 7. Bewusst draußen (YAGNI)

- Kein 2D, keine langen Aktionsketten, keine Wertfunktion/TD.
- Keine Hindernisse, kein bewegtes Futter.

## 8. Risiken

- **Relationale Repräsentation:** Falls eine einzelne Schicht es nicht stabil lernt, wäre eine versteckte Schicht (drittes Areal) der nächste Schritt — als Befund festhalten, nicht sofort einbauen.
- **Stabilität:** wie Phase B über lr-Annealing; bei mehr Kombinationen evtl. mehr Episoden nötig.
