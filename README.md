# axo — ein lebendes, kontinuierlich lernendes neuromorphes Wesen

SNN in C++23/CUDA mit rein **lokaler** Plastizität — unüberwacht (STDP), belohnungsmoduliert
(R-STDP) und **tiefes Credit-Assignment ohne Backprop** (Feedback Alignment, Phase F/G).
Läuft auf RTX 5090 (sm_120, CUDA 13.3).

## Build & Test (im Container)
    docker compose run --rm build bash -c "cmake -S . -B build -G Ninja && cmake --build build -j && ctest --test-dir build --output-on-failure"

## Experiment laufen lassen
    docker compose run --rm build ./build/axo --phase 1

## Visualisieren
    docker compose run --rm viz bash -c "pip install -q -r viz/requirements.txt && python viz/plot_raster.py"

## Phase E: drittes Areal — XOR braucht Tiefe (Kleinhirn-Modell) — validiert
    docker compose run --rm build ./build/axo --phase E
    docker compose run --rm build ./build/axo --phase E-diag   # beweist: Hidden-Code separierbar

XOR ist mit einer Schicht beweisbar unlösbar. Lösung über das Marr-Albus-Kleinhirnmodell:
ein **festes spärliches spikendes Hidden-Areal** (Körnerzell-artige Zufalls-Konjunktionen)
expandiert die Eingabe nichtlinear, ein **überwachter Delta-Regel-Readout** (Purkinje-Zelle
mit Kletterfaser-Lehrsignal — lokal, kein Backprop) lernt darauf. Derselbe Readout auf der
Roh-Eingabe scheitert (2/4), auf dem Hidden-Code löst er XOR (**4/4**) — das isoliert den
Nutzen der Tiefe. Hinweis: Reines lokales STDP/R-STDP bildet nur Einzelmerkmal-Detektoren
und löst XOR NICHT (per `--phase E-diag` belegt); die Tiefe + ein Lehrsignal sind nötig.

## Phase F: Echtes lokales Tiefenlernen — die versteckte Schicht lernt SELBST (Feedback Alignment) — validiert
    docker compose run --rm build ./build/axo --phase F
    docker compose run --rm build ./build/axo --phase F-sweep   # Regime: wo Zufall XOR nicht trennt

In Phase E war das Hidden-Areal **fest** (nur der Readout lernte). Echtes Tiefenlernen heißt:
die **versteckte Schicht lernt selbst** — mit Credit-Assignment OHNE Backprop und OHNE
Weight-Transport. Der Mechanismus ist **Feedback Alignment** (Lillicrap 2016) als spikende
**Drei-Faktor-Regel**: der Output-Fehler `e_k = ziel_k − rate_k` wird durch eine **feste
Zufalls-Rückkopplung B** an die Hidden-Schicht projiziert (`δ_j = Σ_k B[j,k]·e_k`); jede
Synapse updatet rein lokal als `ΔW = lr · (Pre×Post-Eligibility) · Modulator`. Output-Schicht:
Modulator = `e_k` (Delta-Regel); Hidden-Schicht: Modulator = `δ_j` (projizierter Fehler).
Dafür gibt es eine neue Primitive `reward_update_vec` (pro-Neuron-Modulator statt globalem
Skalar) — unit-getestet (`test_fa`).

Bei einem **kleinen** Hidden-Areal (H=16), in dem zufällige Gewichte XOR **nicht** linear
trennen, baut FA den Hidden-Code rein lokal um: **linear trennbar vorher 2/4 → nachher 4/4**.
Die gleich große **eingefrorene** Zufallstiefe bleibt bei **2/4**. Das isoliert die Aussage:
die nutzbare Tiefe wurde **gelernt**, nicht durch Zufallsexpansion geschenkt. (Der ebenfalls
gedruckte spikende 2-Neuronen-greedy-eval ist bei H=16 zu rauschanfällig und nur Nebenmaß;
maßgeblich ist die lineare Trennbarkeit = was ein lokaler Delta-Readout erreicht.)

## Phase G: Echtes lokales Tiefenlernen IM MASSSTAB — MNIST (Feedback Alignment) — validiert
    # MNIST nach data/ legen (train-images-idx3-ubyte, train-labels-idx1-ubyte)
    docker compose run --rm build ./build/axo --phase G

Derselbe Mechanismus, skaliert: **784 → H=200 → 10**, spikende FA-gelernte Hidden-Schicht,
lokaler Delta-Readout auf den Hidden-Raten. Drei **größengleiche** Bedingungen trennen
„Skalierung" von „Lernen":

| Netz (gleiche Größe) | Test-Genauigkeit |
|----------------------|------------------|
| flach (linearer Readout auf Pixeln) | 82 % |
| tief, Hidden **eingefroren-zufällig** | **15 %** |
| tief, Hidden **GELERNT via FA** | **45 %** |

Bei identischer Größe (H=200) schlägt die **gelernte** Tiefe die eingefrorene Zufallstiefe um
das **~3-fache** — nicht die Neuronenzahl, sondern das **lokale Lernen der Tiefe** bringt die
Leistung (die LLM-Logik im Kleinen: große *gelernte* Netze ≫ große *zufällige*). Ehrlich:
tief < flach, weil die Spike-Ratencodierung roher Pixel auf einer fast linearen Aufgabe
Information verliert — der **Tiefenvorteil** zeigt sich am nichtlinearen XOR (Phase F), nicht
auf linear trennbarem MNIST. Beide Phasen zusammen sind das Gesamtbild von Tiefenlernen:
gelernte Tiefe schlägt Zufallstiefe, und am stärksten dort, wo die Aufgabe Nichtlinearität
verlangt.

## Phase I: Kontinuierliches Lernen — das Hirn erweitert sein Wissen — validiert
    docker compose run --rm build ./build/axo --phase I

Ein *Hirn* lernt nicht eine feste Aufgabe, sondern **immer Neues dazu, ohne das Alte zu
verlernen**. Genau das ist das Kennzeichen eines selbstlernenden Hirns — und der Punkt, an dem
Standard-KI scheitert (**katastrophales Vergessen**: lernt sie B, überschreibt sie A).

Hier werden **14 überlappende Muster NACHEINANDER** eingeführt — jedes alte wird *nie wieder
gezeigt*. Nach jedem neuen Muster wird gemessen, wie viele der bisher gesehenen das Hirn noch
unterscheidet. Der Mechanismus, der das Wissen wachsen lässt, ist rein lokal und steckt schon
im Modell: **Homöostase** (adaptive Schwelle — wer feuert, wird „müde") **rekrutiert für jedes
neue Muster freie Neuronen**, statt belegte zu überschreiben; **laterale Hemmung + Gewichts-
Normalisierung** halten den Code spärlich und selektiv (wenig Interferenz). Der Müdigkeits-
Zustand klingt langsam ab, sodass dauerhaft belegte Neuronen geschützt bleiben, transient
feuernde sich aber erholen (freie Reserve).

| Strom | Coverage über die bisher gesehenen Muster (1…14) | Endstand (Mittel) |
|-------|--------------------------------------------------|-------------------|
| **MIT** Homöostase | 1 2 3 4 5 6 7 8 9 9 10 8 10 13 — folgt der Diagonale | **~10/14** |
| OHNE (Kontrolle)   | 1 2 3 4 5 5 6 6 6 5 5 6 6 6 — gedeckelt | ~6/14 |

Unter Kapazitätsdruck (14 Muster, nur 50 Neuronen) **erweitert das Hirn mit Rekrutierung sein
Wissen kontinuierlich** und hält ~10 Konzepte; ohne den Mechanismus überschreiben neue Muster
die alten und es bleibt bei ~6. Das ist die Kernfähigkeit eines kontinuierlich lernenden
Hirns — *dazulernen, ohne zu verlernen* — mit rein lokalen Regeln sichtbar gemacht.

## Phase J: Das VERKÖRPERTE Hirn — ein Tierchen lernt zu leben — validiert
    docker compose run --rm build ./build/axo --phase J

Der Höhepunkt: kein Einzelmechanismus mehr, sondern **alles zusammen in einem lebenden Loop**.
Ein Tierchen lebt in einer 7×7-Welt und lernt in **einem durchgehenden Leben** (24 000 Schritte,
kein Episoden-Reset) aus den Folgen seiner **eigenen** Handlungen zu jagen — rein lokal:

    Sinnesareal (egozentrische Ortszellen: wo ist Futter relativ zu mir?)
      → Motorareal (4 Aktionen, Winner-take-all)
      → Belohnung beim Näherkommen/Fressen → reward-modulierte Plastizität (R-STDP)

| | Futter pro 3000 Schritte |
|---|---|
| Zufalls-Baseline (ungelernt) | **4** |
| Leben (lernt): 143 → 434 → 441 → 415 → 420 → 394 → 365 → 380 | **~400** |

Das Tierchen startet praktisch hilflos (≈ Zufall) und lernt von selbst zu jagen — die Futterrate
steigt um den **Faktor ~95**. Am Lebensende löst es greedy **97,7 % aller** Start/Futter-Lagen,
hat also die *Regel* „bewege dich zum Futter" gelernt, nicht bloß einen Weg. **Wahrnehmen,
Handeln und Lernen in einem einzigen, kontinuierlichen, rein lokalen Loop** — kein Backprop,
kein zentraler Optimizer, kein Reset. Damit das Tierchen nicht dauerhaft in einer seltenen
Politik-Falle hängenbleibt, „verdirbt" Futter nach einer Weile (taucht neu auf) — der Rest ist
das, was das Hirn aus eigenem Erleben aufbaut.

## Phase K: Sehen & Handeln — das Wesen lernt seine Wahrnehmung (Stufe 1) — validiert
    docker compose run --rm build ./build/axo --phase K

Statt einer fest verdrahteten Ortszell-Codierung lernt das Wesen seine **Wahrnehmung selbst** —
und handelt darauf. Aus der egozentrischen Netzhaut (wo ist das Futter relativ zu mir?)
organisieren sich **zwei getrennte räumliche Kanäle** per STDP: ein **x-Areal** über die Spalten
(Futter links/rechts), ein **y-Areal** über die Zeilen (oben/unten). Jedes bildet rein
unüberwacht eine eigene **Ortszell-Karte** (laterale Hemmung, keine Ermüdung). Eine „kritische
Periode" entwickelt zuerst das Sehen (zufällige Exploration), dann lernt der Motor (R-STDP) auf
dem **entwirrten, selbst-gelernten** Code zu jagen:

    Netzhaut → x-Areal (STDP-Ortszellen) ┐
               y-Areal (STDP-Ortszellen) ┴→ Motor (4 Aktionen, R-STDP)

| | Futter pro 3000 Schritte |
|---|---|
| Zufalls-Baseline (ungelernt) | **3** |
| Leben (lernt): 1 → 50 → 171 → 248 | **~156** |

Das Wesen jagt auf seiner **selbst-gelernten Sicht** — Futterrate ~**52×** über Zufall, und greedy
löst es **94 % aller** Start/Futter-Lagen. Der Schlüssel war die **Entwirrung**: eine *konjunktive*
Sehkarte („Futter ist im NO-Feld") ist für eine einzelne lokale Motorschicht nicht steuerbar
(dieselbe Wand wie bei tiefem Lernen, Phase F/G) — *getrennte* Achsen-Kanäle dagegen schon,
genau wie die entwirrten Ortszellen in Phase J, nur dass die Wahrnehmung hier **gelernt** ist.
Wahrnehmung **und** Steuerung, beides rein lokal, kein Backprop.

## Das lebende Wesen — `--live` (Stufe 0 + 1 vereint) — validiert
    docker compose run --rm build ./build/axo --live      # eine Lebensphase; mehrfach aufrufen

Hier wird aus den Einzel-Phasen **ein einziges, kohärentes Wesen mit durchgehender Biografie**.
Jeder Aufruf von `--live` ist eine Lebensphase: das Wesen **erwacht**, zeigt sein aktuelles
Können, **lebt & lernt** 6000 Schritte, **schläft** und sichert seinen ganzen Zustand. Über
Container-/Prozess-Neustarts hinweg macht es weiter, wo es war — der ganze Hirnzustand liegt in
`being/` (`sx.bin`, `sy.bin`, `motor.bin`, `life.txt`; gitignored).

Es vereint alles Bisherige:
- **lebt durchgehend** (Persistenz, Stufe 0) — kein Reset, eine fortlaufende Biografie (Alter,
  Mahlzeiten, Lebensphasen),
- **sieht mit selbst-gelernten Augen** (Stufe 1): bei der **Geburt** öffnet es „zum ersten Mal
  die Augen" — zwei kritische Perioden entwickeln erst das Sehen, dann die Jagd-Fertigkeit,
- **handelt** auf dieser Sicht und wird über sein Leben besser (R-STDP),
- **lebt aus eigenem Hunger** (Stufe 1, Triebe): ein Energiehaushalt treibt es an; die Energie
  ist Teil seiner Biografie und persistiert mit,
- **exploriert aus Neugier** (Stufe 2): ist es *satt*, jagt es nicht stur weiter, sondern
  **erkundet** seine Welt aus Habituations-Neugier — es deckt im Leben alle Zellen ab,
- **meidet Gefahr**: eine Gefahrenzelle kostet Energie; nach dem ersten Schmerz **merkt** es sie
  sich und meidet sie.
- **kategorisiert Objekte mit geerdeten Symbolen & antizipiert** (Stufe 3 + Erwartung integriert):
  Nahrung gibt es **nahrhaft** vs **giftig** (je distinkte Erscheinung). Ein bei der Geburt
  **unüberwacht** gebildetes Symbol-Areal (Reinheit **1.0**, Template-Readout) erkennt den Typ; das
  Wesen lernt aus seinen **Energie-Konsequenzen** den **Wert** jedes Symbols. Und es **wittert den
  Typ schon beim Erscheinen** und läuft Giftiges **gar nicht erst an** (Antizipation, Phase X) — es
  spart die Wege zum Gift. Dieses Wissen **persistiert**: geboren *naiv*, erwacht *erfahren*.

Damit lebt es *reich*: **jagen wenn hungrig, erkunden wenn satt, Gefahr meiden, Gift schon am
Erscheinen wittern und meiden** — aus Hunger, Neugier, gelernten Werten und Vorhersage, alles in
einem Wesen. Der Antizipations-Gewinn ist **messbar**: über vier Leben steigen die Mahlzeiten
86 → 108 → 121 → 122 (vorher ~57–74 ohne Wittern), während kaum noch Gift gefressen wird (~13/Leben,
meist geboren-naiv/Erkundung) und ~190 giftige Futter pro Leben antizipativ gemieden werden — ohne
hinzulaufen. Neugier (49/49) und Gefahr-Meiden bleiben dabei intakt. (Ehrlich: die Symbol-/Wert-
Bindung nutzt dieselbe gelieferte Struktur wie Phase S/T/X; ein verhungerndes Wesen riskiert noch
gelegentlich.)

Beleg (getrennte Prozess-Neustarts): das Wesen **erwacht im Zustand, in dem es einschlief**:

| Leben | erwacht | Mahlzeiten (hungrig/satt) | erkundet | Gefahr (früh→spät) |
|-------|---------|---------------------------|----------|--------------------|
| 1 (Geburt) | voll | 96 (86 / 10) | **49/49** | 1 → **0** |
| 2 | hungrig (8) | 112 (95 / 17) | 49/49 | 1 → 0 |

Es jagt v.a. wenn hungrig, **erkundet seine ganze Welt** wenn satt, und **lernt die Gefahr zu
meiden** (tritt einmal drauf, dann nie wieder). Die frühere reine Hunger-Version:

| Leben | erwacht mit | gefressen (hungrig/satt) | schläft mit |
|-------|-------------|--------------------------|-------------|
| 1 (Geburt) | voll | 117 (110 / 7) | 50 (satt) |
| 2 | 50 (satt) | 150 (127 / 23) | 38 (hungrig) |

Ein Wesen, das **lebt, sieht, sich erinnert und aus eigenem Antrieb handelt** — alles aus eigener
Erfahrung, rein lokal gelernt. Das Fundament, an das die nächsten Stufen andocken (`ROADMAP.md`).

### Zuschauen — `--watch`
    docker compose run --rm build ./build/axo --watch

Schaut **Axo**, dem lebenden Wesen, in Echtzeit zu (farbiges ASCII, englische Anzeige, ein Frame
pro Schritt) — in seiner **12×10-Welt** mit **drei Gefahrenzellen** (jede wird einzeln durch
Schmerz gelernt). Es lädt **sofort dein gespeichertes Wesen** (aus
`being/`) — sonst wird eins geboren (mit sichtbarem Fortschritt). **Strg-C** beendet jederzeit
sauber — und die Session zählt zu Axos EINEM Leben: Hirn, Wertgedächtnis und Alter werden nach
`being/` gesichert. Beim Zuschauen lernt es **weiter** (R-STDP-Motor beim Jagen, Futterwert aus
der Konsequenz — auch Gift schmeckt jetzt wie in `--live`: Energie runter, Wert gelernt).

Sichtbar ist die ganze Welt **und das Hirn**:

```
   Axo — a living being   age 12640  step 25  meals 2 (lifetime 96)
   energy [####------]  44 (hungry)

   . . . . O . . . . . .       O Axo  * food  x poison  ! hazard
   . . . . . . . . . ! .       | hungry — hunting food >
   . . * . . . . . . . .
                               == Brain (firing neurons) ==
                               Eye    x:..+###+..  y:..+###+..  (place cells: where is the food)
                               Motor: N[####]< E[ ] S[ ] W[ ]   -> N (direction)
                               Smell: food smells GOOD -> eat   (symbol area)
                               Drive: hunger [######----] -> HUNT
```

Man sieht alles: **Energie/Hunger**, **Jagen** vs **neugieriges Erkunden** (wenn satt), die **Gefahr**
(`!`, die es meidet), und vor allem die **Antizipation** — erscheint giftiges Futter, blinkt kurz ein
`x` mit „smells POISON — refuses to even go there". Im **Hirn-Panel** feuern live die Augen-Ortszellen
(Futterrichtung), die Motor-Aktionsneuronen (Gewinner markiert), das Geruchs-/Wert-Symbol (GOOD/TOXIC)
und der Hunger-Trieb.

> Hinweis: `--live` und `--watch` teilen sich Weltgröße (12×10) und Hirn (48 Ortszellen je
> Seh-Achse, 8 Symbol-Neuronen). Ein älteres Wesen aus einer kleineren Welt passt nicht auf
> die neue Netzhaut und wird beim ersten Start neu geboren.
>
> **Warum nicht größer?** Das *Perzept* skaliert (Futterrichtung ist selbst bei 21×21 noch zu
> 0.95 linear dekodierbar), aber der lokale R-STDP-*Motor* (im Kern REINFORCE) erreicht jenseits
> ~12×10 keine Jagd-Kompetenz mehr — eine ehrliche, offene Forschungs-Wand (Details in
> `ROADMAP.md`, Abschnitt „Motor-Skalierung").

## Phase S: Geerdete Symbole (Stufe 3) — validiert
    docker compose run --rm build ./build/axo --phase S

Erster Schritt zu **Symbolen, die in der eigenen Erfahrung verankert sind** — kein LLM-Sprech,
sondern ein diskretes inneres Token, das eine **nichtlineare Kategorie handlungsfähig** macht.
Aufgabe: ein Objekt hat zwei Sinnesmerkmale (verrauscht über die Retina kodiert); die Kategorie
ANNÄHERN/MEIDEN ist `Merkmal1 XOR Merkmal2` — also **nicht linear** aus den Rohsinnen lesbar.

**Ehrliche Metrik, vorweg festgelegt** (nicht fakebar):

| | gemessen | Ergebnis |
|---|---|---|
| **M1** Emergenz & Entsprechung | Reinheit / NMI Token↔Kombi (Labels nur zur Auswertung) | **0.99 / 0.95** ✓ |
| **M2** kausale Erdung — Symbol-Agent | Korrekt-Aktionsrate | **0.99** ✓ |
| **M2** Ablation — Roh-Agent (linear) | dito | 0.52 (Zufall) |
| **M2** Kontrolle — Zufalls-Token-Agent | dito | 0.51 (Zufall) |

**Bestanden — und beide Hürden zählen:**
- Zwei Merkmals-Areale organisieren sich **unüberwacht** (STDP + WTA + abklingende Habituation) je
  einen sauberen Detektor pro Merkmalswert (Reinheit 0.99). Token = gebundenes Paar der Gewinner.
- Der **Roh-Agent bei 0.52** beweist: die Kategorie ist *echt nichtlinear* — ohne Symbol nicht
  handelbar. Der **Zufalls-Token bei 0.51** beweist: es ist die **Bedeutung** des Tokens, nicht
  bloß „ein zusätzlicher Eingang". Der **Symbol-Agent löst die Aufgabe (0.99)**.

**Ehrlich zur Reichweite:** die *Merkmals*-Detektoren **emergieren** (unüberwacht); die **Bindung**
der beiden zu einem Kombi-Token ist als quantisierter Index **geliefert** — derselbe „entwirren +
quantisierter Relais"-Bias wie die x/y-Achsen beim Sehen (Phase K) und die Paarung in Phase Pc. Die
XOR-Nichtlinearität löst der Motor über das saubere Token. Lehre aus dem Bauweg (4 Anläufe): das
Monopol kompetitiver Spiking-Zellen bricht erst die **abklingende** Habituation (`tau_theta≈1500`,
wie Phase I), und die Aktionsauswahl braucht den **raten-basierten `LinReadout`** statt eines
2-Neuronen-Spiking-WTA (WTA-Pathologie, wie Phase F/Pc) — beide Fixe kamen aus den eigenen Befunden.

## Phase T: Sequenzen (Stufe 4) — validiert
    docker compose run --rm build ./build/axo --phase T

Vom *einzelnen* Symbol (Stufe 3) zur **zeitlichen Sequenz**. Aufgabe über **3 Symbole** {A,B,C}:
`go = (Symbol2 == Nachfolger(Symbol1))` im Zyklus A→B→C→A. Das hängt von **beiden** Symbolen **und
ihrer Reihenfolge** ab (z.B. `AB` → go, `BA` → nein).

| Agent | sieht | Korrektrate |
|-------|-------|-------------|
| **Sequenz** (geordnetes Token `[tok1·S+tok2]`) | beide Symbole + Reihenfolge | **0.99** ✓ |
| gedächtnislos | nur das zweite Symbol | 0.46 |
| Beutel | beide Symbole, *ohne* Reihenfolge | 0.53 |

**Bestanden — und beide Ablationen zählen:** Der Sequenz-Agent löst die Regel (0.99), während beide
Kontrollen klar scheitern (sogar unter den trivialen Basiswert): der **gedächtnislose** Agent braucht
das **Gedächtnis** an das erste Symbol, der **Beutel**-Agent die **Reihenfolge**.

**Der Schlüssel, der >2 Symbole knackte (Reinheit 0.64 → 0.99):** Lernen und Auslesen **trennen**.
Die Rezeptivfelder entstehen per Spiking-STDP+WTA+Habituation (emergent), aber das **Auslesen** des
Tokens läuft über einen **deterministischen Template-Match** (`argmax_j w_j·input` über die gelernten
Felder), *nicht* über ein spikendes argmax — letzteres wird durch die im Fenster akkumulierende
Habituation destabilisiert, was bei >2 Moden zusammenbricht. Mit der Entkopplung (+ Zellen ~4·K)
clustert das Areal 3 Moden sauber (Reinheit **0.99**).

**Ehrlich zur Reichweite:** Die *Bindung* der zwei Zeitschritte zu einem geordneten Token ist
geliefertes **Zeit-Slotting** (Register „erst/dann", wie das Merkmals-Slotting in S). Und: **K=4+
degradiert noch** (Reinheit ~0.67–0.71 selbst mit mehr Zellen) — das Coverage-Problem der kompetitiven
Cluster-Bildung wächst mit K; K≥4 sauber zu bekommen (Init-Seeding / Conscience-Tuning) ist offene
Arbeit. Belegt: **K=2 und K=3 sauber, K≥4 offen.**

## Phase X: Zeitliche Erwartung / Antizipation — validiert
    docker compose run --rm build ./build/axo --phase X

Von der Sequenz zur **Vorhersage**: ein **Hinweis** (A/B) beim Erscheinen des Futters sagt dessen
**Wert** voraus (A → nahrhaft, B → giftig). Das Futter ist erst nach einem Weg erreichbar — der
Hinweis liegt in der **Vergangenheit**, die Entscheidung in der **Gegenwart**, und die Erscheinung
bei Ankunft ist **nicht** wertvorhersagend. Nur wer den Hinweis über die Zeitlücke **hält**, kann
antizipativ richtig entscheiden.

| Agent | Entscheidet aus | Korrektrate |
|-------|-----------------|-------------|
| **Erwartung** (hält den vergangenen Hinweis) | Vergangenheit | **1.00** ✓ |
| gedächtnislos | nur der (nicht-vorhersagenden) Gegenwart | 0.48 (Zufall) |

Hinweis-Symbol-Reinheit **1.00** (unüberwacht, Template-Readout). **Bestanden:** der Erwartungs-Agent
handelt **aus Vorhersage** (1.00), der gedächtnislose bleibt bei Zufall — die wertrelevante Information
lag in der **Vergangenheit**, also ist Arbeitsgedächtnis nötig. **Ehrlich zur Reichweite:** der
Wert-aus-Konsequenz wird gelernt; das **Halten** des Hinweises ist ein gelieferter Latch (Register,
wie das Zeit-Slotting in T). Dies ist der validierte *Mechanismus* — die Einbettung ins lebende
`--live`-Wesen (Gift schon am Erscheinen meiden, ohne hinzulaufen) ist der nächste Schritt.

## Phase L: Innere Triebe — das Wesen handelt aus eigenem Antrieb — validiert
    docker compose run --rm build ./build/axo --phase L

Der Schritt vom *dressierten* Jäger (Designer-Belohnung „näher = gut") zum Wesen mit **eigenem
Antrieb**. Es bekommt einen **Energie-/Hunger-Haushalt**: Energie sinkt mit jedem Schritt
(Stoffwechsel), Fressen füllt sie auf. Der Antrieb entsteht **intern** aus dem Hunger —
biologisch **incentive salience**: ist das Wesen *satt*, ist Futter kaum reizvoll (Netzhaut
dunkel) → es jagt nicht; wird es *hungrig*, leuchtet Futter auf → es jagt. Eine kritische
Periode lernt zuerst die Jagd-*Fertigkeit* (volle Salienz), danach steuert der *Trieb* das
Verhalten.

| | Energie (Mittel) | Hungersnöte (früh→spät) | frisst hungrig vs satt |
|---|---|---|---|
| **MIT Trieb** | **48** (gesunde Mitte) | **14 → 6** (lernt zu überleben) | **0.049 vs 0.010** (~5× mehr wenn hungrig) |
| ohne Trieb | 95 (überfrisst) | 0 → 0 | 0.088 vs 0.149 (zustandsblind) |

Das Trieb-Wesen **reguliert sich selbst**: es hält seine Energie in einer gesunden Mitte und
frisst v.a. *wenn es hungrig ist* — kein designtes Belohnungssignal mehr, das Verhalten
entspringt einem **inneren Bedürfnis**. Das Wesen ohne Trieb überfrisst sich stur. Ein Schritt
Richtung „Selbst": das Wesen handelt aus sich heraus.

## Phase P: Tiefe-erzwingende Aufgabe (Parität) — Befund: die Mehrschicht-Wand
    docker compose run --rm build ./build/axo --phase P

Ein **kontrollierter Tiefen-Test** statt MNIST (das fast linear ist und Tiefe nie *braucht*).
N-Bit-**Parität** (XOR über N Bits) ist linear unlösbar, und mit kleiner Hidden-Breite scheitert
auch *eine* Schicht bei größerem N — die „freie Straße", auf der ein Tiefennutzen überhaupt
sichtbar werden *kann*. Gemessen mit dem **richtigen Lineal**: der **Trennbarkeit** des
Hidden-Codes (Offline-Perzeptron), nicht dem verrauschten spikenden Readout.

| N (Kombis) | flach (linear) | 1-Hidden | 2-Hidden (schichtweise) |
|------------|----------------|----------|--------------------------|
| 2 (XOR)    | 2/4 (fehl) | **4/4** (löst) | – |
| 4 (Parität)| 8/16 | **5/16** (fehl) | **6/16** (fehl) |

**Zwei Befunde, sauber belegt:**
1. **Die Aufgabe erzwingt Tiefe:** dieselbe 1-Hidden-Schicht, die XOR voll löst (**4/4**), scheitert
   an 4-Bit-Parität (**5/16**, unter Zufall). Eine Schicht reicht nicht.
2. **Die spikende Mehrschicht-Kopplung liefert die Tiefe NICHT:** die zweite Schicht fängt den
   Einbruch nicht auf (6/16 ≈ 5/16). „Tiefe hilft" ist hier *nicht* demonstrierbar — nicht weil
   die Bühne fehlt, sondern weil die **Kopplungswand real ist**.

**Methodische Lehre** (teuer gelernt): der *behavioral*-Readout verkauft eine funktionierende
Schicht unter Wert — er zeigt für XOR nur 2/4 (50 %), obwohl der Hidden-Code **4/4-trennbar**
ist. Erst die Separierbarkeits-Messung deckt auf, was wirklich gelernt wurde; eine einzelne
verrauschte Zahl kann in die Irre führen. Zusammen mit Phase F/G ist „echtes Tiefenlernen" bei
**einer** gelernten Schicht erreicht; **mehrschichtig** bleibt die offene Forschungswand.

## Phase Pc: Kompositionelle Tiefe — knackt Parität-4 (16/16)
    docker compose run --rm build ./build/axo --phase Pc

Die Mehrschicht-Wand (Phase P) durch **Zerlegung** geknackt:
`Parität-4 = XOR(XOR(b0,b1), XOR(b2,b3))` — zwei XOR-**Module** (je auf *einem* Bit-Paar) plus ein
spikender **Kombinierer**, dieselbe „entwirren"-Lehre wie beim Sehen (Phase K). Die Zerlegung
(Paarung + Sub-Ziele) ist der *gelieferte* induktive Bias, wie die x/y-Achsen beim Sehen.

| Weg | Ergebnis |
|-----|----------|
| Modul A / B (XOR auf je 1 Paar) | 4/4 / 4/4 |
| Ensemble-Relais A / B (Mehrheit über Module) | `[0110]` / `[0110]` (sauber) |
| **B) Kombinierer über gelernte Module → quantisierter Relais** | **16/16 behavioral, 16/16 separierbar** |
| C) Orakel-Relais `[0110]` (Kontrolle) | 16/16 separierbar (12/16 behav., Readout-Seed) |
| A) Kombinierer über **verteilten** Code `[codeA\|codeB]` | **6/16** (scheitert) |

**Der echte Pfad löst Parität-4 mit 16/16** (gelernte XOR-Module → Ensemble-dekodierter Relais →
spikender FA-Kombinierer; deterministisch reproduziert). Drei Zutaten sind nötig — und das ist der
Ertrag:

1. **Robuste Basis-Operation.** Entscheidend war die **exakte Phase-F-XOR-Config** (16 aktive
   Neuronen/Bit, `w_norm=0.2·N`, `present=60`). Mit einem schwachen Eingang (8/Bit, `w_norm=0.5·D`)
   ist das Basis-XOR nur *marginal* separierbar und Komposition scheitert (8/16). **Die Wand war nie
   „Tiefe", sondern die Robustheit der Basis-Operation.** Marginales XOR lässt sich nicht stapeln,
   solides schon.
2. **Quantisierter Inter-Areal-Relais.** Über den *verteilten* Code scheitert es weiter (A: 6/16) —
   das Signal zwischen den Arealen **muss** ein quantisiertes Entscheidungs-Bit sein (wie
   labeled-line-Spikes im Gehirn), kein roher distributed code. Ein **Ensemble** (Populationskodierung,
   „viele Neuronen") macht das Relais-Bit zuverlässig sauber.
3. **Kompositionelle Struktur** statt einer monolithischen Schicht, die das verschränkte Ganze
   entwirren soll.

> **Wie dieser Befund entstand (ehrlicher Forschungsbogen):** ein erster Lauf meldete „13/16 knackt
> es" — **Artefakt** (Online-Readout kollabierte zu konstantem Relais `[1111]`, Offline-Probe
> overfittete Rauschen). Korrektur ergab dann einen scheinbar *decisiven Negativbefund* (8/16, „XOR
> fundamental marginal") — der aber **config-abhängig** war: mit dem schwachen Eingang. Erst die
> **robuste Phase-F-Config** zeigte das wahre Bild: 16/16. Lehre an mich selbst: behavioral +
> Orakel-Kontrolle + hohe Wiederholung gegen Mess-Artefakte — **und** Negativbefunde auf
> Config-Abhängigkeit prüfen, bevor man sie „fundamental" nennt.

## Phase M: Emergente Neugier via Habituation (Stufe 2) — validiert
    docker compose run --rm build ./build/axo --phase M

Stufe 2: **intrinsische Motivation**, die aus einem **neuronalen Baustein emergiert** statt aus
einem hand-codierten Zähler. Kein Futter, kein Ziel, keine Belohnung — die Neuheit ist die
**Homöostase (Gewöhnung, `theta`)** in einem spikenden **Ortszell-Areal**: besuchte Orte
*habituieren* (ihr Ortssignal wird schwach), das Wesen wird zum *un-habituierten* (Neuen)
gezogen. Welt: zwei Räume, verbunden durch **eine einzige Tür**; Wände werden als Karte entdeckt.

| Schritt | 300 | 800 | 1500 | 6000 |
|---------|-----|-----|------|------|
| **neugierig** | 85 | **85** | 108 | 111 |
| Zufall | 47 | 55 | 56 | 111 |

Das neugierige Wesen findet die Tür und deckt die Welt **viel schneller** ab als ein Zufalls-
Wanderer, der **im Startraum gefangen** bleibt (@800: 85 vs 55 von 111 Zellen). Der **entscheidende
emergente Zusatz**: weil Gewöhnung langsam **abklingt**, wird Altes wieder neu → das Wesen bleibt
**lebenslang neugierig**. Im letzten Lebensdrittel besucht es noch **95 verschiedene Zellen** (vs
56 beim Zufall) — es „beendet" die Exploration nie, sondern hält seine Welt frisch. Ein Zähler
(monoton) könnte das nicht. Schön: *dieselbe* Homöostase, die in Phase I Wissen vor Vergessen
schützt, treibt hier die Neugier.

**Ehrlich:** der Neuheits-**Antrieb** ist jetzt neuronal/emergent (Gewöhnung), und das lebenslange
Verhalten folgt aus der `theta`-Abklingdynamik. Die Aktions-*Auswahl* vergleicht noch explizit die
Gewöhnung der Nachbarzellen (kein reiner Spike-Reflex). Ein erster Versuch, das rein über einen
R-STDP-Motor zu treiben, scheiterte lehrreich: eine reward-getriebene Politik **konvergiert** zu
einer festen Gewohnheit und kann dann gerade *nicht* mehr explorieren — Neugier braucht eine nie
festfrierende Triebkraft, und die liefert die abklingende Gewöhnung.

## Phase A: Agent lernt aus Belohnung (R-STDP) — validiert
Assoziative Wahl: 4 Reize, 4 Aktionen, sofortige Belohnung. Lauf in Sekunden.
    docker compose run --rm build ./build/axo --phase A

Ergebnis: gleitende Trefferquote steigt von ~25% (Zufall) auf ~99% — der Agent lernt
per reward-modulierter Plastizität (Eligibility-Traces + globales Dopamin-Signal d(t)),
die richtige Aktion je Reiz zu wählen. Zwei-Areal-Mini-Gehirn: sensorische Eingabe →
motorisches Areal (Winner-take-all), Lernen über das Belohnungssignal. Nächste Stufe:
verzögerte Belohnung (1D-Futtersuche).

## Phase B: 1D-Futtersuche mit verzögerter Belohnung (R-STDP) — validiert
    docker compose run --rm build ./build/axo --phase B

Der Agent spürt seine Position auf einer Strecke (Futter in der Mitte), bewegt sich
links/rechts und bekommt die Belohnung erst am Futter. Über Eligibility-Traces verteilt
R-STDP die verzögerte Belohnung zurück auf die Schritte, die hinführten. Mit Lernraten-
Annealing stabil ~99% Erfolg, mittlere Schritte ~2.3 (Optimum ~2.0). Erster Schritt mit
temporalem Credit-Assignment; nächste Stufe: variable Futterposition / 2D.

## Phase D: variable Futterposition — Generalisierung (R-STDP) — validiert
    docker compose run --rm build ./build/axo --phase D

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
1. Lauf:     docker compose run --rm build ./build/axo --phase C
2. Heatmap:  docker compose run --rm viz bash -c "pip install -q -r viz/requirements.txt && python viz/plot_selectivity.py selectivity_phaseC.bin viz/out/selectivity.png"

Ergebnis: das Netz organisiert seine Neuronen von selbst so, dass jedes der 6 Muster
durch eigene, selektive Neuronen repräsentiert wird — `patterns_covered = 6/6`,
`mean_selectivity ≈ 0.98`. Das ist der validierte Beweis, dass das Hirn aus einem
rohen Spike-Strom unüberwacht Struktur bildet. Diese stabilisierten Lernparameter
(laterale Hemmung + Gewichts-Normalisierung) gehen in Phase A (agentisch, R-STDP).

## Phase 3: unüberwachtes MNIST-Lernen (Infrastruktur, Tuning offen)
1. MNIST nach `data/` legen (train-images-idx3-ubyte, train-labels-idx1-ubyte).
2. Training:    docker compose run --rm build ./build/axo --phase 3
3. Felder:      docker compose run --rm viz bash -c "pip install -q -r viz/requirements.txt && python viz/plot_receptive_fields.py weights_phase3.bin viz/out/receptive_fields.png"
4. Genauigkeit: docker compose run --rm build ./build/axo --phase 3-eval

Status: Pipeline läuft vollständig, aber Ziffernselektivität braucht noch Hyperparameter-
Tuning (vgl. Phase C, wo die Lerndynamik auf kontrollierten Mustern sauber stabilisiert
wurde). Aktuell Klassifikationsgenauigkeit auf Zufallsniveau — bewusst nicht weiter
getunt, da der Fokus auf der agentischen Richtung (Phase A) liegt.
