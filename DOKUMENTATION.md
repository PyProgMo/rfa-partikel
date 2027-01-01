# Technische Dokumentation

Wie die Simulation rechnet, warum sie so gebaut ist und wie man sie ändert. Ergebnisse und Kurzfassung
stehen in der [README](README.md).

1. [Einrichten und starten](#1-einrichten-und-starten)
2. [Aufbau des Codes](#2-aufbau-des-codes)
3. [Physik eines Korns](#3-physik-eines-korns)
4. [Förderband und Messung](#4-förderband-und-messung)
5. [Klassifikatoren](#5-klassifikatoren)
6. [Experimente und Auswertung](#6-experimente-und-auswertung)
7. [Ergebnisdateien](#7-ergebnisdateien)
8. [Einstellungen](#8-einstellungen)
9. [Entscheidungen und Gründe](#9-entscheidungen-und-gründe)
10. [Bekannte Fehler und Grenzen](#10-bekannte-fehler-und-grenzen)
11. [Erweitern](#11-erweitern)

## 1. Einrichten und starten

Getestet mit Python 3.13 unter Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python test_physik.py                # 14 Tests, wenige Sekunden
```

Eine GPU ist nicht nötig. Ist die Grafikkarte zu alt für das aktuelle PyTorch, installiert man vorher die
CPU-Version: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

| Befehl | Was passiert | Ziel |
|---|---|---|
| `python main.py` | voller Lauf: Folie (3 Startwerte) und Gummiband (1 Startwert) | `ergebnisse/` |
| `python main.py --schnell` | dasselbe mit wenig Daten, nur zum Testen des Codes | `ergebnisse_schnell/` |
| `python main.py --abstand 1.5 3 5 10` | Abstandsversuch für diese mittleren Abstände in cm | `ergebnisse/` |
| `python main.py --schrott` | Schrottversuch: vergoldete Körner, Fremdmaterial, seltenes Gold | `ergebnisse/` |
| `python abbildungen.py` | zeichnet die Abbildungen neu, ohne zu rechnen | `ergebnisse/` |

`--ausgabe ORDNER` wählt bei allen Befehlen einen anderen Ordner. Vorhandene Dateien werden überschrieben.
`--schnell` lässt sich mit `--abstand` oder `--schrott` kombinieren. Zahlen aus `--schnell` sind nicht aussagekräftig.

Der volle Lauf dauert auf 2 CPU-Kernen etwa 15 min, auf älteren Prozessoren deutlich länger. Die Abstände
sind unabhängig voneinander und lassen sich parallel rechnen, je Kern einer:

```bash
for cm in 1.5 3 5 10; do OMP_NUM_THREADS=1 python main.py --abstand $cm & done; wait
python abbildungen.py
```

## 2. Aufbau des Codes

```text
physik.py            foerderband.py            modelle.py            main.py            abbildungen.py
Röhre, Korn,    ->   Körner auf dem Band, ->   CNN, Random      ->   Experimente,  ->   Abbildungen aus
Detektor             Rauschen, Datensatz       Forest, Bayes         Kennzahlen         ergebnisse/
```

| Datei | Wichtigste Teile |
|---|---|
| `physik.py` | `roehrenspektrum()`, `linien_und_anregung()`, `detektorantwort()`, Klasse `Roentgenanlage` |
| `foerderband.py` | `zusammensetzung()`, Klasse `Foerderband` mit `lauf()`, `datensatz()` |
| `modelle.py` | `SpektrenCNN`, `trainiere_cnn()`, `trainiere_rf()`, `bayes_wahrscheinlichkeit()` |
| `main.py` | `trainiere_modelle()`, `experiment()`, `abstandsversuch()`, `schrottversuch()`, `goldschwelle()`, `differenz_ki()` |
| `abbildungen.py` | je Abbildung eine Funktion `fig_...`, dazu `alle()`, `abstand()` und `schrott()` |
| `test_physik.py` | Vergleich mit bekannter Physik |

`foerderband.datensatz()` liefert ein Dictionary. Jeder Eintrag hat eine Zeile je Korn:

| Schlüssel | Inhalt |
|---|---|
| `spektrum` | Zählungen in 1024 Kanälen |
| `klasse` | Index in der Klassenliste des Bands, sonst `foerderband.KLASSEN` |
| `material` | Name des Materials, bei „Sonstiges“ zum Beispiel `Stahl` |
| `goldschicht` | Dicke der Goldschicht in µm, 0 ohne Schicht |
| `durchmesser` | in mm |
| `anteile` | Massenanteile in der Reihenfolge von `physik.ELEMENTE` |
| `messzeit` | in s |
| `laenge` | mittlerer Bandweg je Korn in cm, daraus folgt der Durchsatz |
| `lauf` | Nummer des Bandlaufs, für Aufteilung und Konfidenzintervalle |

Kleines Beispiel, aus dem Projektordner heraus:

```python
import numpy as np, torch
import foerderband as fb, modelle as mo

band = fb.Foerderband(abstand=5.0)                              # mittlerer Abstand 5 cm
lauf = band.lauf(250, 0.010, np.random.default_rng(0))          # 250 Körner, je 10 ms

netz = mo.SpektrenCNN(len(fb.KLASSEN)).to(mo.GERAET)
netz.load_state_dict(torch.load("ergebnisse/cnn.pt", map_location=mo.GERAET))
p = mo.cnn_wahrscheinlichkeit(netz, lauf["spektrum"])
print("richtig erkannt:", (p.argmax(1) == lauf["klasse"]).mean())
```

## 3. Physik eines Korns

Einheiten: eV, cm, g. Ein Spektrum hat 1024 Kanäle zu 20 eV, von 3,0 bis 23,48 keV. Alle Stoffdaten
stammen aus der Datenbank `xraydb`.

**Röhre** (`roehrenspektrum`). 40 kV, Rhodium-Anode. Bremsstrahlung nach Kramers auf einem 100-eV-Raster,
geschwächt durch 100 µm Aluminium und 2 cm Luft, auf Summe 1 normiert:

$$N(E) \propto \left(\frac{U_0}{E}-1\right) e^{-\mu_{Al}\rho t-\mu_{Luft}\rho t}$$

Dazu kommen die Rh-K-Linien mit dem 0,20-fachen der Bremsstrahlungsphotonen über 5 keV (vor dem Filter).

**Anregung** (`linien_und_anregung`). Ein Photon schlägt ein Loch in eine Schale $s$, wenn $E>E_s$. Mit dem
Kantensprung $r_s$ und den tieferen offenen Schalen $s'$:

$$p_s(E)=\tau(E)\left(1-\frac{1}{r_s}\right)\prod_{s'}\frac{1}{r_{s'}}$$

Coster-Kronig-Übergänge verschieben Löcher zwischen den L-Schalen, bevor sie fluoreszieren:

$$n_{L1}=p_{L1},\quad n_{L2}=p_{L2}+f_{12}\,p_{L1},\quad n_{L3}=p_{L3}+f_{23}\,p_{L2}+f_{13}\,p_{L1}$$

Dabei enthält $f_{13}$ schon den Umweg über L2 (`total=True`). Mit Fluoreszenzausbeute $\omega_s$ und
Linienanteil $g_l$ ist die Ausbeute einer Linie $y_l(E)=n_s(E)\,\omega_s\,g_l$.

**Korn** (`Roentgenanlage.korn`). Jedes Korn ist eine homogene Platte. Die Sherman-Gleichung für reine
Primäranregung berücksichtigt die Absorption auf dem Weg hinein und hinaus:

$$I_l=A\sum_E N(E)\,w_i\,y_l(E)\,\frac{1-e^{-\chi m}}{\chi},\qquad \chi=\frac{\mu(E)+\mu(E_l)}{\sin 45^\circ}$$

$w_i$ ist der Massenanteil, $m$ die Masse pro Fläche, $A$ die Kornfläche. Kohärente und inkohärente
Streuung nutzen dasselbe Tiefenintegral, die Compton-Energie gilt für 90°. Das Band wird genauso gerechnet
(`_band`), mit Zn- und Fe-Spuren.

**Deckschicht** (`korn(..., schicht=...)`, `_lage`). Liegt über dem Korn eine Schicht mit Massenbelegung $m_s$, liefert sie
ihr eigenes Spektrum nach derselben Gleichung. Das Signal des Kerns wird auf dem Weg hinein und hinaus geschwächt:

$$I_l^{\,Kern}\;\to\;\text{Summand}\cdot e^{-\chi_s m_s},\qquad \chi_s=\frac{\mu_s(E)+\mu_s(E_l)}{\sin 45^\circ}$$

Die Schicht liegt nur oben, nicht auf der Rückseite oder am Rand.

**Detektor** (`detektorantwort`, `fwhm`). Silizium-Driftdetektor, 0,5 mm Si hinter 12,5 µm Be und 2 cm Luft:

$$\mathrm{FWHM}(E)=\sqrt{60^2+2{,}355^2\cdot 0{,}115\cdot 3{,}65\cdot E}\ \ \text{(eV)}$$

Das ergibt 132 eV bei 5,9 keV. Dazu kommen der Si-Escape-Peak bei $E-1740$ eV und ein flacher Sockel aus
unvollständig gesammelter Ladung (1,5 % der Zählungen).

## 4. Förderband und Messung

`Foerderband.lauf()` simuliert einen Bandabschnitt mit einer Spur Körner:

1. **Körner würfeln.** Klasse gleich verteilt, Durchmesser log-gleichverteilt von 0,1 bis 3 mm. Dicke und
   Fläche schwanken um eine Kugel gleicher Größe (Faktoren 0,6 bis 1,4 und 0,7 bis 1,3).
2. **Körner auflegen.** Der freie Abstand ist exponentialverteilt, der Mittelwert ist `abstand`.
3. **Beleuchten.** Während das Band das Messfenster $L=5$ mm durchfährt, liegt ein Korn unter einem
   Gauß-Fleck mit 4 mm Halbwertsbreite. Für ein Korn mit Versatz $\Delta x$ und Querversatz $y$:

$$g=e^{-y^2/2\sigma^2}\,\frac1L\int_{-L/2}^{L/2}e^{-(\Delta x+u)^2/2\sigma^2}\,du$$

4. **Aufsummieren.** Das Korn, je drei Nachbarn auf beiden Seiten, der Untergrund des Bands und 100
   Dunkelzählungen pro Sekunde. So verfälschen nahe Nachbarn das Spektrum.
5. **Detektor** (`_detektor`). Die Energieskala driftet je Messung um 0,1 % (Standardabweichung). Zwei
   Photonen innerhalb von $\tau_p=100$ ns zählen als eines (Pile-up), nach jedem Photon ist der Detektor
   $\tau_d=1$ µs blind. Mit Gesamtrate $R$ und Messzeit $t$:

$$p=1-e^{-R\tau_p},\qquad \lambda=\left[(1-p)\,r+\frac p2\,\frac{r*r}{R}\right]e^{-R\tau_d}\,t,\qquad n\sim\mathrm{Poisson}(\lambda)$$

**Zählrate.** Alles ist so skaliert, dass ein 1-mm-Kupferkorn in der Strahlmitte 50.000 Zählungen/s liefert.
Das ist eine freie Annahme, und **alle Prozentzahlen hängen davon ab**.

**Messzeit, Bandtempo und Durchsatz** sind gekoppelt: Das Band fährt in der Messzeit $t$ genau ein
Messfenster weit. Durchsatz ist Tempo geteilt durch den mittleren Bandweg je Korn (gerundete Werte):

| Messzeit | Bandtempo | Körner/s bei 1,5 cm | bei 3 cm | bei 5 cm | bei 10 cm |
|---|---|---|---|---|---|
| 2 ms | 2,5 m/s | 161 | 83 | 50 | 25 |
| 10 ms | 0,5 m/s | 32 | 17 | 10 | 5 |
| 50 ms | 0,1 m/s | 6 | 3 | 2 | 1 |

**Klassen:** Cu, Ta, Au, Nd (rein), Cu-Au, Cu-Ta, Ta-Au (je 10 bis 90 Gew.-%) und NdFeB (27 bis 33 Gew.-% Nd,
1 % B, Rest Fe).

## 5. Klassifikatoren

**1D-CNN** (`SpektrenCNN`, 76.232 Parameter)

- Eingabe ist die Wurzel der Zählungen (`vorbereiten`), damit das Rauschen in allen Kanälen ähnlich groß ist.
- Drei Blöcke aus Faltung, BatchNorm, ReLU und MaxPool, dann `Flatten`, Dropout 0,3 und zwei lineare Schichten.
- Training mit AdamW und OneCycle über 12 Epochen. Behalten wird die Epoche mit dem kleinsten
  Validierungsfehler.

**Random Forest** (`trainiere_rf`). 400 Bäume auf 513 Merkmalen: 256 Bänder zu 80 eV als Zählungen, dieselben
als Anteil am Gesamtsignal, und das Gesamtsignal.

**Bayes-Näherung** (`bayes_wahrscheinlichkeit`). Nur in der Simulation möglich: Jedes Spektrum wird mit
rauschfreien Vorlagen $v$ zufälliger Körner verglichen, die Poisson-Wahrscheinlichkeit wird je Klasse gemittelt.

$$p(n\mid c)=\Big\langle \exp\Big(\sum_k n_k\ln v_k-\sum_k v_k\Big)\Big\rangle_{v\in c}$$

Sie zeigt, wie viel ein besseres Modell noch bringen könnte. Bei großen Körnern passen zu wenige Vorlagen,
dort liegt sie zu niedrig und wird nicht gezeichnet.

## 6. Experimente und Auswertung

**Daten.** Training, Validierung und Test sind eigene Bandläufe zu 250 Körnern mit eigenen Zufallszahlen:

| Datensatz | Seed | Körner (voll) | Messzeit |
|---|---|---|---|
| Training | 1 | 30.000 | zufällig, 2 bis 50 ms |
| Validierung | 2 | 5.000 | zufällig, 2 bis 50 ms |
| Test | 3 | 10.000 je Messzeit | fest: 2, 10, 50 ms |
| Bayes-Vorlagen | 4 | 80.000 | wie der Test |

**Hauptlauf** (`experiment`). Vergleicht CNN, Random Forest und Bayes-Näherung auf dünner Folie und auf Gummi.

**Abstandsversuch** (`abstandsversuch`). Frage: Was bringt es, Körner zu vereinzeln, und was kostet es an
Durchsatz? Für jeden Abstand werden drei CNNs und ein Random Forest neu trainiert. Zum Vergleich läuft das
gespeicherte CNN des Hauptlaufs mit, das nur 1,5 cm Abstand kennt (`cnn_fest`). Die Testkörner sind bei jedem
Abstand dieselben, nur ihre Lage ändert sich.

**Schrottversuch** (`schrottversuch`). Frage: Was bleibt von der Erkennung, wenn Körner vergoldet sind, Fremdmaterial
mitfährt und Gold selten ist? Drei CNNs und ein Random Forest lernen zehn Klassen aus 37.500 gleich häufigen Körnern.
Getestet wird bei 10 ms mit 10.000 gleich verteilten Körnern (Seed 3) und mit 40.000 Körnern im Gemisch
`foerderband.SCHROTT` (Seed 5), auch die Nachbarkörner stammen dann aus dem Gemisch.

- *Umrechnen auf Häufigkeiten:* Das Training war gleich verteilt, also ist $p(c\mid n)\propto p_{CNN}(c\mid n)\cdot h_c$ mit
  der Häufigkeit $h_c$.
- *Goldschwelle:* Kleinste Schwelle für $p(\mathrm{Au})$, bei der auf 40.000 weiteren Körnern (Seed 6) mindestens 80 % der
  als Au sortierten Körner Gold sind. Es gibt je eine Schwelle für alle Körner und für Körner ab 1 mm. Die Größe müsste in
  einer Anlage die Kamera liefern.
- *Warum die Schwelle nötig ist:* „Sonstiges“ ist im Gemisch 130-mal so häufig wie Gold. Schon 1 % Restzweifel des
  Netzes reicht, damit ein Goldkorn dort landet.

**Konfidenzintervalle** (`differenz_ki`, `quote_ki`). 95 %, durch Ziehen ganzer Bandläufe, weil Nachbarn im selben Lauf
nicht unabhängig sind. Sie enthalten nicht die Streuung zwischen den Startwerten des Trainings.

**Regeln für neue Versuche**

- Einstellungen nur auf Validierungsdaten wählen, nie auf dem Test (Seed 3).
- Mehrere Startwerte rechnen, bevor man einen Unterschied zwischen Modellen behauptet.

## 7. Ergebnisdateien

| Datei | Inhalt |
|---|---|
| `ergebnisse.json` | Kennzahlen des Hauptlaufs: `folie` und `gummi`, darin je Messzeit (`"10 ms"`) ein Block |
| `vorhersagen.npz` | Vorhersage je Testkorn auf Folie, Schlüssel wie `"10 ms/cnn0"`, `"10 ms/klasse"` |
| `cnn.pt` | Gewichte des CNN, Folie, Startwert 0 |
| `abstand_1.5cm.json` usw. | Kennzahlen des Abstandsversuchs, eine Datei je Abstand |
| `schrott.json` | Kennzahlen des Schrottversuchs, darin Precision und Recall je Klasse mit Intervall |
| `cnn_schrott.pt` | Gewichte des CNN mit zehn Klassen, Startwert 0 |
| `*.png` | Abbildungen |

| Feld je Messzeit | Bedeutung |
|---|---|
| `genauigkeit` | Anteil richtig erkannter Körner, `cnn` ist der Mittelwert der Startwerte |
| `nach_groesse` | dasselbe je Größenklasse, Grenzen in `groessen_mm` bzw. `main.GROESSEN` |
| `cnn_minus_rf`, `bayes_minus_cnn`, `cnn_minus_fest` | Differenz, untere und obere Grenze des 95-%-Intervalls |
| `cnn_ki`, `cnn_je_seed` | nur Abstandsversuch: Intervall der CNN-Genauigkeit und Einzelwerte der Startwerte |
| `koerner_pro_s_und_spur` | Durchsatz |

## 8. Einstellungen

Alle Annahmen stehen als Konstanten am Anfang der Dateien.

| Größe | Konstante | Wert | Datei |
|---|---|---|---|
| Röhrenspannung | `U_ROEHRE` | 40 kV | `physik.py` |
| Filter | `FILTER_AL` | 100 µm Al | `physik.py` |
| Bandmaterial | `FOLIE`, `GUMMI` | 0,1 mm bzw. 3 mm | `physik.py` |
| Messfenster | `MESSFENSTER` | 5 mm | `foerderband.py` |
| Strahlfleck | `STRAHL_FWHM` | 4 mm | `foerderband.py` |
| Mittlerer Abstand | `ABSTAND` oder `Foerderband(abstand=...)` | 1,5 cm | `foerderband.py` |
| Korngröße | `KORN_MIN`, `KORN_MAX` | 0,1 bis 3 mm | `foerderband.py` |
| Zählrate | `REFERENZRATE` | 50.000/s | `foerderband.py` |
| Goldschicht | `GOLDSCHICHT` | 0,1 bis 5 µm | `foerderband.py` |
| Fremdmaterial, Gemisch | `SONSTIGES`, `SCHROTT` | frei angenommen | `foerderband.py` |
| Messzeiten | `MESSZEIT_TRAINING`, `MESSZEITEN_TEST` | 2 bis 50 ms | `main.py` |

**Fallen**

- Konstanten in der Datei ändern, nicht zur Laufzeit von außen. `SIGMA` und der Standardabstand werden beim
  Import festgelegt, eine spätere Zuweisung wie `fb.ABSTAND = 10` wirkt nicht.
- `REFERENZRATE` gilt in der Strahlmitte. Ein kleinerer `STRAHL_FWHM` bedeutet hier also gleiche Intensität pro
  Fläche, nicht gleiche Röhrenleistung.
- `MESSFENSTER` muss mit dem Strahlfleck schrumpfen, sonst ist das Korn nur einen kleineren Teil der Zeit
  beleuchtet. Das Fenster bestimmt auch das Bandtempo und damit den Durchsatz.
- Nach Änderungen an Modell, Physik oder Klassen passt das gespeicherte `cnn.pt` nicht mehr. Dann erst den
  vollen Lauf rechnen, danach den Abstandsversuch.

## 9. Entscheidungen und Gründe

| Entscheidung | Grund |
|---|---|
| 40 kV, Nd nur über L-Linien | liegt unter der Nd-K-Kante (43,6 keV) |
| Rhodium-Anode | die L-Linien einer Wolfram-Anode (etwa 8,4 und 9,7 keV) lägen auf Ta- und Au-Linien |
| NdFeB als eigene Klasse | Nd kommt in Geräten praktisch nur in Magneten vor |
| dünne Folie als Band | Gummi liefert rund 28-mal so viel Untergrund |
| 100-eV-Raster der Röhre | 250 eV erzeugte künstliche Wellen im Untergrund |
| `Flatten` statt Global Pooling | die Lage eines Peaks verrät das Element |
| Wurzel der Zählungen | macht Poisson-Rauschen in allen Kanälen ähnlich groß |
| Aufteilung nach Bandläufen | Nachbarn verfälschen gegenseitig ihre Spektren |
| Messzeiten im Training 2 bis 50 ms | ein Modell für viele Bandtempi |
| Random Forest mit Zählungen und Anteilen | nur Zählungen wären unfair, weil die Messzeit schwankt |
| Bayes-Näherung | trennt „Modell zu schwach“ von „Messung zu verrauscht“ |

## 10. Bekannte Fehler und Grenzen

**Im Code**

1. Überlappende Messfenster bekommen unabhängiges Rauschen. In echt teilen sich zwei Körner mit weniger als
   5 mm Abstand dieselben Photonen.
2. Photonen außerhalb von 3 bis 23,5 keV fehlen bei Totzeit und Pile-up. Die Rate ist dadurch um wenige Prozent
   zu niedrig.
3. Neue Elemente erfordern Änderungen an mehreren Stellen, siehe [Erweitern](#11-erweitern).
4. `bayes` und `bayes_minus_cnn` sind nur für kleine Körner eine Obergrenze.
5. JSON-Dateien werden ohne festes `encoding="utf-8"` gelesen und geschrieben. Unter Windows kann das stören.
6. Ist die Umgebungsvariable `PYTHONSAFEPATH` gesetzt, finden sich die Skripte gegenseitig nicht.

**In der Aussage**

- Die Körner sind Platten ohne Oxid, Rauheit oder Schatten auf dem Band. Schichten gibt es nur im Schrottversuch und nur
  als Gold direkt auf Kupfer, ohne die übliche Nickelschicht dazwischen.
- Kunststoff ist ohne Wasserstoff gerechnet und streut dadurch etwas zu schwach. Lot ist ohne Silber gerechnet.
- Intervalle von genau 100 % bis 100 % im Schrottversuch heißen nur, dass unter den wenigen als Au sortierten Körnern (rund
  15 je Startwert) kein falsches war.
- Sekundäranregung fehlt, zum Beispiel Cu-Fluoreszenz durch Au-Linien.
- C, O, Al und Si haben keine Linien über 3 keV. Kunststoff, Glas und Aluminium wären nur über Streuung sichtbar.
- Im Hauptversuch sind alle Klassen gleich häufig, im Schrottversuch sind die Häufigkeiten angenommen, nicht gemessen.
- Die Testkörner sind bei allen Messzeiten und Abständen dieselben. Das ist gut für Vergleiche, ersetzt aber
  keine unabhängige Wiederholung.
- Die Hyperparameter des CNN wurden nicht optimiert.

## 11. Erweitern

**Neue Klasse aus vorhandenen Elementen:** Name in `foerderband.KLASSEN` ergänzen. Zweistoffmischungen wie
`"Au-Nd"` funktionieren sofort, andere Mischungen brauchen einen Zweig in `zusammensetzung()`. Danach neu trainieren.

**Neues Element:**

1. In `physik.ELEMENTE` **hinten** anfügen. Kupfer muss an Position 0 bleiben, weil die Referenzrate und zwei Tests
   darauf bauen.
2. Leichte Elemente ohne feste Reindichte (wie O) brauchen einen Eintrag in `physik.DICHTE_GEBUNDEN`.
3. In `test_physik.py` die stärkste Linie des Elements ergänzen und die Tests laufen lassen.

**Neues Fremdmaterial:** Massenanteile in `foerderband.SONSTIGES` eintragen, danach `--schrott` neu rechnen.

**Neues Band:** Dictionary wie `physik.FOLIE` anlegen. Die Mischung muss Zn und Fe enthalten, notfalls mit Anteil 0.

**Neuer Versuch:** `abstandsversuch()` ist die Vorlage: Band anlegen, `trainiere_modelle()` aufrufen, für jede
Messzeit testen, Kennzahlen als JSON speichern.

Nach jeder Änderung an der Physik: `python test_physik.py`.
