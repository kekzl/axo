# Entwicklungsplan — vom Spike-Netz zum lebenden Wesen

> Ziel: kein vorgefertigtes System, sondern ein **Wesen, das wie ein Baby anfängt** (kann
> erst fast nichts) und durch **eigenes Erleben** wächst — verkörpert, kontinuierlich lernend,
> mit der Zeit Konzepte, Kommunikation und einer eigenen Persönlichkeit. Es **lebt virtuell**
> in einem Docker-Container: ein durchgehendes Leben, das über Container-Neustarts hinweg
> weitergeht.

Heutiger Stand (auf `main`, 2026-06-02): die **Lernregeln**, ein durchgehend lebendes,
verkörpertes Wesen (`--live`) und die Stufen **0 bis 4** sind realisiert —
unüberwachte Selbstorganisation (STDP, Phase C), belohnungsmoduliertes Handeln (R-STDP,
Phase A/B/D), tiefes lokales Credit-Assignment (Feedback Alignment, Phase F/G), kontinuierliches
Lernen ohne Vergessen (Homöostase-Rekrutierung, Phase I), ein Tierchen, das in einem Leben
foragieren lernt (Phase J), selbst-gelernte entwirrte Wahrnehmung (Phase K), innere Triebe
(Phase L), emergente lebenslange Neugier (Phase M), geerdete Symbole (Phase S), Sequenzen
(Phase T) und zeitliche Antizipation (Phase X). **Alles rein lokal, kein Backprop, kein
zentraler Optimizer.** Das Wesen lebt durchgehend in `--live`, sieht mit eigenen Augen, jagt aus
eigenem Hunger, ist neugierig, meidet Gefahr und wittert Futtertypen antizipativ am Erscheinen.

**Offen bleibt Stufe 5 (Persönlichkeit & Erinnerung)** sowie echte Forschungs-Wände: generische
verteilte Tiefe > 1 (nur kompositionell mit sauberem Relais geknackt, Phase Pc), Symbol-Clustering
K ≥ 4, und Selbst-Erweiterung des Hirns (neue Neuronen zur Laufzeit anlegen).

Entwicklung heißt ab hier nicht „neue Algorithmen erfinden", sondern: **dem Wesen einen
durchgehenden Körper, eine reichere Welt, einen Reifungsplan und einen Bezugsmenschen geben** —
die Fähigkeiten *emergieren* aus dem Erleben.

---

## Leitprinzipien

1. **Ein durchgehendes Leben.** Der ganze Hirnzustand (Gewichte, Schwellen `theta`, Spuren)
   wird auf Platte gesichert und beim Start geladen. Das Wesen *existiert* kontinuierlich, kein
   Reset pro Lauf. Continuity of self ist die Wurzel von Persönlichkeit.
2. **Geerdet (grounded).** Jedes Konzept und später jedes Symbol ist an *erlebte* Sinnes- und
   Handlungsmuster gebunden — nie ein freischwebendes Token. Das unterscheidet dieses Wesen
   grundlegend von einem körperlosen Sprachmodell.
3. **Reifung statt Vorprogrammierung.** Das Hirn *wächst* (neue Areale/Neuronen) nach einem
   Entwicklungsplan oder unter Kapazitätsdruck (Rekrutierung, Phase I). Fähigkeiten werden
   freigeschaltet, indem Körper/Welt/Bezugsperson reicher werden — nicht einkodiert.
4. **Lokal bleiben.** Alle neuen Mechanismen müssen mit lokaler Plastizität + Neuromodulation
   auskommen (Dopamin = Belohnung; später Aufmerksamkeit/Erregung als globale Gating-Signale).
5. **Ehrlich messen.** Jede Stufe hat ein beobachtbares Kriterium („woran sehen wir, dass es
   funktioniert"), im Stil der bisherigen Phasen.

---

## Entwicklungsstufen

### Stufe 0 — Geburt & Gedächtnis (Persistenz)  · ✅ ERLEDIGT
Das Wesen bekommt ein **dauerhaftes Selbst**: Serialisierung des gesamten Netzzustands
(`save/load` für Gewichte, `theta`, Konfiguration je Areal) und eine oberste **Lebensschleife**,
die beim Start den Zustand lädt, eine Weile lebt/lernt, und ihn wieder sichert. Dazu ein
**Lebenslog** (was ist passiert, Kennzahlen über die Zeit).
- *Baut auf:* `get/set_theta`, `get/set_weights`, `write_weights`.
- *Meilenstein:* Container stoppen und neu starten → das Wesen macht da weiter, wo es war
  (Futterrate bleibt erhalten, nicht zurück auf Zufall).

### Stufe 1 — Säugling (Sensomotorik, lernende Wahrnehmung)  · ✅ ERLEDIGT (Phase K + L)
Heute sind die „Augen" fest verdrahtet (Ortszellen). Jetzt **lernt das Sinnesareal selbst** per
STDP + laterale Hemmung (Phase C) aus dem rohen Reizstrom — das Wesen lernt zu *sehen*, nicht
nur zu handeln. Dazu **innere Triebe**: Energie/Hunger als Homöostase → intrinsische Motivation
(Handeln, um einen Sollwert zu halten), statt extern gesetzter Belohnung.
- *Baut auf:* Phase C (Selbstorganisation) + Phase J (verkörperter Loop).
- *Meilenstein:* das selbst-organisierte Sinnesareal bildet stabile, selektive Detektoren für
  Weltzustände, und das Tierchen forscht/frisst getrieben von innerem Hunger.

### Stufe 2 — Kleinkind (Neugier & Weltmodell)  · ✅ Neugier erledigt (Phase M) · Weltmodell offen
Zwei Bausteine, die „Verstehen" anbahnen:
- **Neugier:** Belohnung aus *Vorhersagefehler*/Neuheit → das Wesen exploriert auch ohne
  äußere Belohnung (intrinsic motivation).
- **Vorwärtsmodell:** ein Areal lernt, die *Folge* einer Handlung vorherzusagen (nächster
  Sinneszustand). Das ist die Keimzelle von Planung und von „Bedeutung" (etwas verstehen =
  seine Konsequenzen antizipieren können).
- **Konzeptbildung:** wiederkehrende Muster werden über Rekrutierung (Phase I) zu stabilen,
  dauerhaften Assemblies → ein wachsendes, geerdetes **Konzept-Vokabular**.
- *Baut auf:* Phase I (Rekrutierung) + ein neues Prädiktionsareal (R-STDP auf Vorhersagefehler).
- *Meilenstein:* das Wesen sagt einfache Handlungsfolgen vorher; neue Weltsituationen werden zu
  neuen Konzepten, ohne alte zu überschreiben.

### Stufe 3 — Erste Worte (Symbole & Erdung)  · ✅ ERLEDIGT (Phase S)
Jetzt kommt der **Bezugsmensch** (du, oder ein Skript) ins Spiel: **Symbole/Token werden
zeitgleich mit Erlebnissen präsentiert** (ein Token tritt mit einem Sinnesmuster oder einer
Handlung gemeinsam auf). Hebb/STDP bindet *Symbol ↔ geerdetes Konzept* → **Benennen**: das
Wesen lernt, dass ein Token für etwas steht, das es erlebt hat. Soziales Lernen: Symbol +
Feedback (Belohnung) im Dialog.
- *Baut auf:* Stufe 2 (Konzepte) + ein Sprach-/Symbolareal, gekoppelt an Sinnes-/Motorareale.
- *Meilenstein:* das Wesen ordnet ein gelerntes Token der richtigen erlebten Situation zu
  (und umgekehrt) — kleines, geerdetes Vokabular.

### Stufe 4 — Kindersprache (Sequenz & einfache Syntax)  · ✅ Sequenzen K=2/3 (Phase T) · K≥4 + Antizipation X · offene Syntax bleibt Forschung
Zeitliche Struktur: das Wesen lernt **Symbol-*Folgen*** (Reihenfolge zählt) über temporales
STDP / rekurrente Reservoir-Dynamik → einfache Grammatik, Vorhersage des nächsten Tokens im
Kontext, und **Komposition** geerdeter Symbole zu situationsgebundenen „Sätzen".
- **Ehrlich:** Das ist *kein* LLM und wird auf SNN-Basis auf absehbare Zeit **nicht** offene,
  flüssige Sprache erreichen. Realistisches Ziel: **kleines, geerdetes, kompositionelles
  Kommunizieren** — was wohl näher an echtem „Verstehen" liegt als ein körperloser Textautomat,
  aber bei weitem nicht so eloquent. Diese Stufe ist ein langer, offener Arc.
- *Meilenstein:* korrektes Vorhersagen/Erzeugen kurzer, situationsgebundener Symbolfolgen.

### Stufe 5 — Persönlichkeit & Erinnerung (das Selbst)  · 🔜 IN ARBEIT
- **Episodisches Gedächtnis:** saliente Ereignisse hinterlassen dauerhafte Spuren
  (neuromoduliert konsolidiert).
- **Temperament/Wertesystem:** die individuelle Belohnungs- und Trieb-Geschichte formt
  konsistente Verhaltensneigungen = **Persönlichkeit**. Andere „Erziehung" → anderes Wesen.
- **Lange Ziele:** Handeln über Sekunden/Minuten hinweg, nicht nur Schritt für Schritt.
- *Meilenstein:* zwei Wesen mit identischer Architektur, aber unterschiedlichem Leben, zeigen
  reproduzierbar **unterschiedliche, stabile** Verhaltensprofile.

---

## Querschnitt-Infrastruktur (zieht sich durch alle Stufen)

- **Reifung:** das Hirn fügt Areale/Neuronen nach Plan oder unter Kapazitätsdruck hinzu.
- **Neuromodulation:** Dopamin (da), später Aufmerksamkeit (Acetylcholin-artig) und Erregung
  (Noradrenalin-artig) als globale Signale, die Plastizität/Verstärkung gaten.
- **Schlaf/Konsolidierung:** Offline-Replay stabilisiert Erinnerungen, ohne Neues zu
  verlernen (ergänzt die Rekrutierung aus Phase I).
- **Beobachtbarkeit:** `viz/` + Lebenslog, um dem Wesen beim Wachsen zuzusehen (sein „Tagebuch":
  Rezeptive Felder, Pfade, Konzept-Landkarten, Kennzahlen über die Lebenszeit).
- **Determinismus & Reproduzierbarkeit:** weiterhin LCG statt RNG-Builtins, Zustände versioniert.

---

## Ehrliche Grenzen

- **Sprache** im LLM-Sinn ist mit diesem Ansatz nicht das Ziel und nicht in Reichweite. Der Weg
  zielt auf *geerdete, kleine, kompositionelle* Kommunikation — bewusst bescheiden, dafür echt
  verankert im Erleben des Wesens.
- Jede Stufe ab 2 ist **echte Forschung** mit offenem Ausgang; Stufen 3–4 können lange dauern
  oder Architektur-Umwege brauchen. Wir gehen Stufe für Stufe, mit messbaren Meilensteinen, und
  korrigieren ehrlich, wenn etwas nicht trägt (wie bei der verworfenen 2-Schicht-Tiefe, Phase H).
- „Persönlichkeit" meint hier ein **konsistentes, durch Erleben geformtes Verhaltensprofil** —
  kein Bewusstseinsanspruch.

### Motor-Skalierung — offene Forschungs-Wand

Die verkörperte Welt (`--live`/`--watch`) läuft auf **12×10** (größte verifiziert *jagende*
Welt). Größere Welten sind getestet und liefern einen klaren, ehrlichen Befund:

- **Das Perzept skaliert.** Die selbst-organisierte, entwirrte Sicht kodiert die Futterrichtung
  auch in einer 21×21-Welt sauber: ein linearer Dekoder liest die Richtung aus dem `sx`-Code zu
  **0.95** (Zufall ≈ 0.5). Die Sehkarte ist *nicht* der Engpass.
- **Der Motor skaliert (noch) nicht.** Der lokale R-STDP-Motor (im Kern REINFORCE) erreicht
  jenseits ~12×10 keine Jagd-Kompetenz. Gemessen als „wählt die gierige Politik eine
  distanz-verringernde Aktion?" (policy-correct, Zufall ≈ 0.5) auf 15×15:

  | Lernregel | policy-correct | jagt? |
  |-----------|----------------|-------|
  | Skalar-Belohnung, gierig (Original) | ~0.50 | nein |
  | per-Aktion-Gutschrift (`apply_reward_vec`) | ~0.62 | nein |
  | + schwächere WTA-Hemmung + höhere lr | ~0.67 | nein |
  | nötig | ~0.85 | — |

  Die per-Aktion-Gutschrift + Exploration **verbessern** das Lernen messbar (0.50 → 0.67), aber
  die Lücke zu den überwacht erreichbaren 0.95 ist die bekannte **REINFORCE-Ineffizienz**: ein
  hochvarianter, schwacher Lehrer („Manhattan verringert", für diagonales Futter sind 2/4
  Aktionen korrekt) trägt das Credit-Assignment über den großen Zustandsraum nicht.
- **Nächster Forschungsschritt:** stärkeres lokales Credit-Assignment fürs Handeln — ein
  spikender **Actor-Critic** (gelernter Wert-Baseline statt roher ±1-Belohnung, Advantage-
  moduliert) oder ein dichteres, geerdetes Reward-Shaping. Rein lokal bleiben (Leitprinzip 4).

---

## Nächster konkreter Schritt

**Stufe 5 — Persönlichkeit & Erinnerung.** Das Wesen lebt durchgehend, sieht, jagt, ist neugierig,
meidet Gefahr und antizipiert (Stufen 0–4 stehen). Jetzt das **Selbst**: aus der *individuellen
Lebensgeschichte* ein konsistentes, stabiles Verhaltensprofil formen.

Konkreter erster Brocken — **Temperament aus Erleben** (`--phase Y` als validierter Mechanismus,
dann in `--live` integriert): zwei Wesen mit *identischer Architektur*, aber unterschiedlichem
Leben (z. B. eines in einer kargen/gefährlichen, eines in einer reichen/sicheren Welt aufgewachsen)
entwickeln reproduzierbar **unterschiedliche, stabile** Verhaltensneigungen (Vorsicht vs. Wagemut,
Explorations- vs. Fress-Drang). Trägt der dopaminerge/Trieb-Verlauf einen messbaren,
persistierenden Charakter? Ergänzend: **episodisches Gedächtnis** (saliente Ereignisse
hinterlassen dauerhafte, neuromoduliert konsolidierte Spuren).

*Meilenstein (aus Stufe 5):* zwei identisch gebaute Wesen mit unterschiedlicher Biografie zeigen
reproduzierbar unterschiedliche, stabile Verhaltensprofile — Persönlichkeit als geformtes,
nicht einkodiertes Verhalten.
