# Entwicklungsplan — vom Spike-Netz zum lebenden Wesen

> Ziel: kein vorgefertigtes System, sondern ein **Wesen, das wie ein Baby anfängt** (kann
> erst fast nichts) und durch **eigenes Erleben** wächst — verkörpert, kontinuierlich lernend,
> mit der Zeit Konzepte, Kommunikation und einer eigenen Persönlichkeit. Es **lebt virtuell**
> in einem Docker-Container: ein durchgehendes Leben, das über Container-Neustarts hinweg
> weitergeht.

Heutiger Stand (auf `main`): die **Lernregeln** und ein erster verkörperter Loop existieren —
unüberwachte Selbstorganisation (STDP, Phase C), belohnungsmoduliertes Handeln (R-STDP,
Phase A/B/D), tiefes lokales Credit-Assignment (Feedback Alignment, Phase F/G), kontinuierliches
Lernen ohne Vergessen (Homöostase-Rekrutierung, Phase I) und ein Tierchen, das in einem Leben
foragieren lernt (Phase J). **Alles rein lokal, kein Backprop, kein zentraler Optimizer.**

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

### Stufe 0 — Geburt & Gedächtnis (Persistenz)  · *Fundament, klein*
Das Wesen bekommt ein **dauerhaftes Selbst**: Serialisierung des gesamten Netzzustands
(`save/load` für Gewichte, `theta`, Konfiguration je Areal) und eine oberste **Lebensschleife**,
die beim Start den Zustand lädt, eine Weile lebt/lernt, und ihn wieder sichert. Dazu ein
**Lebenslog** (was ist passiert, Kennzahlen über die Zeit).
- *Baut auf:* `get/set_theta`, `get/set_weights`, `write_weights`.
- *Meilenstein:* Container stoppen und neu starten → das Wesen macht da weiter, wo es war
  (Futterrate bleibt erhalten, nicht zurück auf Zufall).

### Stufe 1 — Säugling (Sensomotorik, lernende Wahrnehmung)  · *naheliegend*
Heute sind die „Augen" fest verdrahtet (Ortszellen). Jetzt **lernt das Sinnesareal selbst** per
STDP + laterale Hemmung (Phase C) aus dem rohen Reizstrom — das Wesen lernt zu *sehen*, nicht
nur zu handeln. Dazu **innere Triebe**: Energie/Hunger als Homöostase → intrinsische Motivation
(Handeln, um einen Sollwert zu halten), statt extern gesetzter Belohnung.
- *Baut auf:* Phase C (Selbstorganisation) + Phase J (verkörperter Loop).
- *Meilenstein:* das selbst-organisierte Sinnesareal bildet stabile, selektive Detektoren für
  Weltzustände, und das Tierchen forscht/frisst getrieben von innerem Hunger.

### Stufe 2 — Kleinkind (Neugier & Weltmodell)  · *mittel*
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

### Stufe 3 — Erste Worte (Symbole & Erdung)  · *anspruchsvoll*
Jetzt kommt der **Bezugsmensch** (du, oder ein Skript) ins Spiel: **Symbole/Token werden
zeitgleich mit Erlebnissen präsentiert** (ein Token tritt mit einem Sinnesmuster oder einer
Handlung gemeinsam auf). Hebb/STDP bindet *Symbol ↔ geerdetes Konzept* → **Benennen**: das
Wesen lernt, dass ein Token für etwas steht, das es erlebt hat. Soziales Lernen: Symbol +
Feedback (Belohnung) im Dialog.
- *Baut auf:* Stufe 2 (Konzepte) + ein Sprach-/Symbolareal, gekoppelt an Sinnes-/Motorareale.
- *Meilenstein:* das Wesen ordnet ein gelerntes Token der richtigen erlebten Situation zu
  (und umgekehrt) — kleines, geerdetes Vokabular.

### Stufe 4 — Kindersprache (Sequenz & einfache Syntax)  · *Forschungsgrenze*
Zeitliche Struktur: das Wesen lernt **Symbol-*Folgen*** (Reihenfolge zählt) über temporales
STDP / rekurrente Reservoir-Dynamik → einfache Grammatik, Vorhersage des nächsten Tokens im
Kontext, und **Komposition** geerdeter Symbole zu situationsgebundenen „Sätzen".
- **Ehrlich:** Das ist *kein* LLM und wird auf SNN-Basis auf absehbare Zeit **nicht** offene,
  flüssige Sprache erreichen. Realistisches Ziel: **kleines, geerdetes, kompositionelles
  Kommunizieren** — was wohl näher an echtem „Verstehen" liegt als ein körperloser Textautomat,
  aber bei weitem nicht so eloquent. Diese Stufe ist ein langer, offener Arc.
- *Meilenstein:* korrektes Vorhersagen/Erzeugen kurzer, situationsgebundener Symbolfolgen.

### Stufe 5 — Persönlichkeit & Erinnerung (das Selbst)  · *durchgehend*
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

---

## Nächster konkreter Schritt

**Stufe 0 — Persistenz.** Den Hirnzustand sichern/laden und eine Lebensschleife bauen, sodass
das Tierchen aus Phase J über Container-Neustarts *weiterlebt*. Das ist klein, sofort machbar,
und verwandelt die bisherigen Einzel-Phasen in **ein Wesen mit durchgehender Biografie** — das
Fundament für alles Weitere.
