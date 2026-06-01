# Design: Agent mit reward-modulierter Plastizität (Phase A)

**Datum:** 2026-06-01
**Status:** Genehmigt (Design), bereit für Plan
**Vorgänger:** Phase C (Selbstorganisation) validiert. Der SNN-Kern + die stabilisierte Lerndynamik werden wiederverwendet.

## 1. Ziel

Aus dem wahrnehmenden Hirn einen **Agenten** machen, der **handelt und aus Belohnung lernt, was zu tun ist** — über reward-modulierte STDP (R-STDP). Erste, kontrollierte Aufgabe mit **sofortiger Belohnung**: assoziative Wahl. Erfolg objektiv messbar (Trefferquote steigt von Zufall auf >90%).

Dies ist der erste agentische Schritt und zugleich der Übergang zu einem **Mehr-Areal-Mini-Gehirn** (sensorisch + motorisch + Neuromodulation).

## 2. Aufgabe: Assoziative Wahl (sofortige Belohnung)

- **S=4 Reize** (disjunkte Muster wie in Phase C, `make_patterns(N=64, 4)`).
- **A=4 Aktionen** (4 Motor-Neuronen).
- Feste richtige Zuordnung: Reiz i → korrekte Aktion i.
- Pro Trial: Reiz präsentieren → Agent wählt Aktion (das am stärksten feuernde Motor-Neuron, Winner-take-all) → **Belohnung d = +1 bei korrekt, −1 bei falsch**.
- **Erfolg:** gleitende Trefferquote steigt von ~25% (Zufall bei 4 Aktionen) auf **>90%**.

## 3. Architektur — zwei Areale + Neuromodulation

```
  Reiz → [Sensorisches Areal]  --R-STDP-->  [Motorisches Areal]  → Aktion
         (N=64 Eingabe-Spikes)              (A=4 Aktionsneuronen, WTA)
                          ▲
                    Dopamin d(t)  ← Belohnung der Umgebung
                  (globaler Neuromodulator, gated das Lernen)
```

- **Sensorisches Areal:** Eingabeschicht (Poisson-encodierter Reiz) — wiederverwendet.
- **Motorisches Areal:** A=4 LIF-Neuronen mit lateraler Hemmung (WTA → gewählte Aktion). Das ist die bestehende `Network`-Struktur mit `n_post = A`.
- **Dopamin d(t):** skalares globales Belohnungssignal, das die Gewichtsänderung freigibt.

## 4. Der Kern: R-STDP mit Eligibility-Traces

Pro plastischer Synapse (sensorisch→motorisch) eine abklingende **Eligibility-Spur** `e`:

1. Während der Präsentation rechnet STDP wie gehabt (`dw = a_plus·pre_trace − a_minus·post_trace`), schreibt das aber **nicht ins Gewicht**, sondern akkumuliert es in die Spur: `e ← e·decay + dw`.
2. Am Trial-Ende: Aktion ablesen → Belohnung `d` bestimmen.
3. **Reward-gated Update:** `w ← clip(w + lr·d·e, 0, w_max)`. Bei Belohnung werden beteiligte Synapsen verstärkt, bei Strafe geschwächt.
4. Eligibility vor jedem Trial zurücksetzen (sofortige Belohnung → frische Spur je Trial). Gewichte pro Trial normalisieren (bounded).

**Exploration** entsteht aus dem Poisson-Rauschen + zufälligen Startgewichten.

## 5. Komponenten

| Modul | Verantwortung | Neu/wiederverwendet |
|---|---|---|
| SNN-Kern, Encoder, Muster | LIF/Hemmung/Normalisierung, Reiz→Spikes | ✅ wiederverwendet |
| `synapse` | + `rstdp_accumulate` (Eligibility) + `reward_update` (reward-gated W-Update) | erweitert |
| `network` | + Eligibility-Puffer, `set_rstdp_mode`, `apply_reward`, `clear_eligibility`; `run_step` routet Plastizität bei R-STDP-Modus in die Spur statt ins Gewicht | erweitert |
| `main.cu` | `run_phaseA()`: Trial-Schleife + triviale Umgebung (korrekte Aktion = Reizindex) + Trefferquoten-Metrik; CLI `--phase A` | erweitert |

Die Umgebung ist trivial (Reizindex = korrekte Aktion) und wird inline im Treiber gehalten (YAGNI: kein eigenes Modul).

## 6. Erfolgskriterien

- Code: kompiliert, `--phase A` läuft in Sekunden, druckt die gleitende Trefferquote über die Trials; Unit-Tests grün (R-STDP-Kernel + Netz-Verhalten).
- Wissenschaftlich (nach Tuning): **gleitende Trefferquote > 90%** über die letzten Trials, klar steigend von ~25%.

## 7. Bewusst draußen (YAGNI)

- Keine Bewegung/verzögerte Belohnung (das ist die nächste Stufe: 1D-Futtersuche).
- Kein gelerntes sensorisches Vor-Areal (erst roher Reiz → Motor; spätere Erweiterung).
- Kein 2D-Gitter, keine Wertfunktion/TD-Learning (distal-reward-Problem — späteres Neuland).

## 8. Risiken

- **R-STDP-Tuning:** Lernrate `lr`, Eligibility-Abkling `decay`, Schwelle, Hemmung und Reward-Vorzeichen müssen ausbalanciert sein, sonst lernt der Agent nicht oder läuft weg. Mitigation: kontrollierte 4×4-Aufgabe mit sofortiger Belohnung und objektiver Trefferquote, schnelle Iteration — derselbe Ansatz wie Phase C.
- **Exploration:** Falls ein Motor-Neuron früh alles dominiert, wird zu wenig exploriert. Mitigation: Normalisierung + Poisson-Rauschen; ggf. Reward-Baseline.
