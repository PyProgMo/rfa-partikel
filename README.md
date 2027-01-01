# RFA-Partikel: Metallkörner auf dem Förderband erkennen

Simulation einer Röntgenfluoreszenz-Sortierung (RFA) für Körner von 0,1 bis 3 mm und Vergleich
zweier Klassifikatoren: ein kleines 1D-CNN (PyTorch) und ein Random Forest.

**Alle Daten sind simuliert.** Das Projekt zeigt, welche Größen die Erkennung begrenzen. Es sagt
nicht voraus, wie gut eine echte Anlage arbeitet.

## Starten

```bash
pip install -r requirements.txt
python test_physik.py        # prüft die Physik, wenige Sekunden
python main.py --schnell     # Probelauf, unter 1 min
python main.py               # voller Lauf, ca. 15 min auf 2 CPU-Kernen
python main.py --abstand 1.5 3 5 10   # Abstandsversuch: Erkennung gegen Durchsatz
python main.py --schrott     # Schrottversuch: vergoldete Körner, Fremdmaterial, seltenes Gold
```

Formeln, Aufbau des Codes, Einstellungen und bekannte Fehler: [DOKUMENTATION.md](DOKUMENTATION.md)

Eine GPU wird genutzt, wenn PyTorch sie findet (auch AMD mit ROCm), ist aber nicht nötig.
Der volle Lauf schreibt nach `ergebnisse/`, der Probelauf nach `ergebnisse_schnell/`. Mit
`--ausgabe ORDNER` lässt sich ein eigener Ordner wählen. Vorhandene Dateien darin werden überschrieben.

## Ergebnis

![Genauigkeit nach Korngröße](ergebnisse/genauigkeit.png)

Acht Klassen, Raten ergibt 12,5 %. Je Messzeit 10.000 Testkörner, dünne Folie als Band:

| Messzeit | 1D-CNN | Random Forest | Differenz CNN − RF (95-%-Intervall) |
|---|---|---|---|
| 2 ms | 55,7 % | 55,7 % | 0,0 Punkte (−0,6 bis 0,6) |
| 10 ms | 64,2 % | 63,8 % | 0,4 Punkte (−0,2 bis 0,9) |
| 50 ms | 69,9 % | 70,5 % | −0,6 Punkte (−1,3 bis 0,1) |

1. **Die Korngröße entscheidet, nicht das Modell.** Bei 10 ms erkennt das CNN 96 % der Körner
   von 2 bis 3 mm, aber nur 23 % der Körner von 0,1 bis 0,2 mm.
2. **CNN und Random Forest sind fast gleich gut.** In dieser Tabelle ist kein Unterschied gesichert. Nur bei
   50 ms und mindestens 3 cm Abstand zwischen den Körnern liegt der Random Forest rund 1 Punkt vorn.
3. **Beide sind nahe an der theoretischen Grenze.** Bei Körnern unter 1 mm und 10 ms erreicht das
   CNN 50,1 %, ein Bayes-Klassifikator, der die Simulation kennt, 52,6 %. Ein besseres Netz
   brächte dort also höchstens wenige Punkte. Mehr bringen bessere Messbedingungen.
4. **Nachbarkörner kosten viel.** 42 % der Körner haben einen Nachbarn im Abstand unter 5 mm. Bei
   10 cm statt 1,5 cm mittlerem Abstand steigt das CNN bei 10 ms von 64,1 % auf 72,0 %. Das kostet
   Durchsatz, siehe [Abstand gegen Durchsatz](#abstand-gegen-durchsatz).
5. **Das Band zählt mit.** Auf 3 mm Gummi statt 0,1 mm Folie fällt das CNN bei 10 ms von 64,2 % auf
   50,9 %, weil das Gummi rund 28-mal so viel Untergrund liefert (ein Startwert).

Verwechselt werden vor allem reine Metalle mit Mischungen, die dasselbe Metall enthalten:

![Verwechslungsmatrix](ergebnisse/verwechslung.png)

### Abstand gegen Durchsatz

![Genauigkeit nach Abstand und Durchsatz](ergebnisse/abstand.png)

Genauigkeit des CNN, für jeden Abstand neu trainiert, Mittel aus drei Startwerten:

| Mittlerer Abstand | 2 ms | 10 ms | 50 ms | Körner/s und Spur bei 10 ms |
|---|---|---|---|---|
| 1,5 cm | 55,8 % | 64,1 % | 69,9 % | 31 |
| 3 cm | 58,2 % | 68,5 % | 76,2 % | 16 |
| 5 cm | 59,8 % | 70,7 % | 78,5 % | 10 |
| 10 cm | 60,1 % | 72,0 % | 80,4 % | 5 |

- **Der Schritt von 1,5 auf 3 cm lohnt am meisten.** Er bringt bei 10 ms 4,5 Punkte und halbiert den
  Durchsatz. Von 5 auf 10 cm kostet noch einmal die Hälfte und bringt nur 1,2 Punkte.
- **Was hilft, hängt von der Korngröße ab.** Ausgehend von 1,5 cm und 10 ms:

  | Korndurchmesser | Ausgangslage | 10 cm Abstand | 50 ms Messzeit |
  |---|---|---|---|
  | unter 0,3 mm | 28,7 % | 35,7 % | 40,2 % |
  | ab 0,3 mm | 80,5 % | 88,8 % | 83,8 % |

  Die kleinsten Körner liefern zu wenige Photonen, ihnen hilft vor allem mehr Signal. Größere Körner werden
  eher durch ihre Nachbarn gestört.
- **Bei gleichem Durchsatz gibt es keinen festen Sieger.** Bei 25 bis 30 Körnern/s ist länger messen besser
  (10 ms und 1,5 cm: 64,1 %, 2 ms und 10 cm: 60,1 %). Bei rund 5 Körnern/s sind 10 ms mit großem und
  50 ms mit kleinem Abstand etwa gleich gut.
- **Neu trainieren bringt wenig.** Das CNN, das nur 1,5 cm Abstand kennt, ist höchstens 1,4 Punkte schlechter.

### Vergoldete Körner, Fremdmaterial und seltenes Gold

![Schrottversuch](ergebnisse/schrott.png)

Bis hier waren alle Körner durchgehend homogen und alle Klassen gleich häufig. Dieser Versuch ergänzt Kupfer mit
0,1 bis 5 µm Gold und eine Klasse „Sonstiges“ (Stahl, Messing, zwei Lote, Aluminium, Glas, Kunststoff). Getestet wird
mit 40.000 Körnern in einem **frei angenommenen** Gemisch: 65 % Sonstiges, 25 % Cu, 5 % vergoldetes Cu, 0,5 % Au.
Alles bei 10 ms und 1,5 cm Abstand.

Reines Gold unter Körnern ab 1 mm, Mittel aus drei Startwerten (altes CNN: einer):

| Verfahren | Als Au sortiert und wirklich Au | Gefundener Anteil des Goldes |
|---|---|---|
| altes CNN, kennt nur die acht Klassen | 10 % | 82 % |
| neu trainiert mit zehn Klassen | 38 % | 85 % |
| dazu auf die Häufigkeiten umgerechnet | 100 % | 20 % |
| dazu eigene Schwelle für Gold | 89 % (82 bis 95 %) | 77 % (68 bis 87 %) |

- **Das alte CNN ist für echtes Material unbrauchbar.** Ab 1 mm hält es 84 % der vergoldeten Kupferkörner für eine
  Cu-Au-Legierung und jedes Stahlkorn für einen NdFeB-Magneten.
- **Neu trainieren reicht nicht, die Entscheidungsschwelle zählt mit.** Weil Gold selten ist, machen schon wenige falsche
  Treffer die Goldfraktion unrein. Die Schwelle wurde auf eigenen Bandläufen gewählt, nicht auf dem Test.
- **Kleine Körner bleiben schwierig.** Über alle Größen sind mit Schwelle 83 % der als Au sortierten Körner Gold, aber nur
  35 % des Goldes werden gefunden.
- **Dicke Schichten lassen sich kaum erkennen.** Bis 0,7 µm erkennt das neue CNN knapp 90 % der vergoldeten Körner ab 1 mm,
  über 1,9 µm nur 18 %. Gold lässt die eigene Strahlung nur aus wenigen µm Tiefe heraus.
- **Die Zahlen gelten nur für dieses Gemisch.** Mit anderen Häufigkeiten ändern sich Precision und beste Schwelle.

## Was simuliert wird

![Beispielspektren](ergebnisse/spektren.png)

| Schritt | Modell | Datei |
|---|---|---|
| Röntgenröhre | 40 kV, Bremsstrahlung nach Kramers plus Rh-Linien, Al-Filter | `physik.py` |
| Absorption | elementspezifisch, mit K- und L-Kanten (Datenbank `xraydb`) | `physik.py` |
| Emission | Fluoreszenzausbeute, Linienverhältnisse, Coster-Kronig-Übergänge | `physik.py` |
| Selbstabsorption | Sherman-Gleichung für endliche Dicke | `physik.py` |
| Detektor (SDD) | 132 eV Auflösung bei 5,9 keV, Escape-Peak, Eintrittsfenster | `physik.py` |
| Förderband | zufällige Abstände, Nachbarkörner im Strahl, Streuung am Band | `foerderband.py` |
| Rauschen, Fehlzählungen | Poisson, Dunkelzählungen, Pile-up, Totzeit, Ladungsverluste, Drift | beide |

**Klassen:** Cu, Ta, Au, Nd (rein), Cu-Au, Cu-Ta, Ta-Au (je 10 bis 90 Gew.-%) und NdFeB (Magnet).
Reines Nd ist ein Modellfall, in Geräten steckt es praktisch nur als NdFeB.

**Schwierige Stellen im Spektrum:** Cu Kα (8,05 keV) und Ta Lα (8,15 keV) liegen näher beieinander,
als der Detektor auflöst. Getrennt werden sie über die übrigen Linien, etwa Ta Lβ bei 9,34 keV.

## Die Modelle

- **1D-CNN** (`modelle.py`, 76.232 Parameter): drei Faltungsblöcke, dann `Flatten`. Global Pooling
  wäre hier falsch, weil die Lage eines Peaks das Element verrät.
- **Eingabe:** Wurzel der Zählungen. Das macht das Poisson-Rauschen in allen Kanälen ähnlich groß.
- **Random Forest:** 80-eV-Bänder als Zählungen und als Anteile am Gesamtsignal. Diese Variante war auf
  separaten Validierungsdaten die beste von 18.
- **Trennung der Daten:** Training, Validierung und Test sind eigene Bandläufe. Nachbarkörner
  beeinflussen sich, deshalb wäre eine zufällige Aufteilung einzelner Körner unsauber.
- **Theoretische Grenze:** Bayes-Klassifikator mit 80.000 rauschfreien Vorlagen. Bei großen Körnern
  reichen die Vorlagen nicht, dort wird sie nicht gezeigt.

## Grenzen der Simulation

- **Zählrate frei gewählt:** 50.000 Zählungen/s für ein 1-mm-Kupferkorn. Davon hängen alle
  Prozentzahlen ab. Eine stärkere Röhre oder mehr Detektorfläche wirkt wie eine längere Messzeit.
- **Körner sind Platten, im Hauptversuch homogen.** Echte Körner sind geschichtet, oxidiert und rau. Der Schrottversuch
  kennt nur Gold direkt auf Kupfer. Echte Kontakte haben dazwischen meist eine Nickelschicht.
- **Nur Primäranregung.** Au-Linien regen in Cu-Au zusätzlich Cu an, das fehlt.
- **Kein Schattenwurf** des Korns auf das Band, das überschätzt den Untergrund bei großen Körnern.
- **Fester Strahlfleck** von 4 mm. Ein kleinerer Fleck würde kleinen Körnern vermutlich helfen.
- **Weitere Annahmen:** Anteil der Rh-Linien, Zn- und Fe-Spuren im Band, Totzeit, Drift.
- **Andere Materialien nur im Schrottversuch,** dort mit je einer festen Zusammensetzung.
- **Häufigkeiten nicht gemessen.** Im Hauptversuch sind alle Klassen gleich häufig, im Schrottversuch frei angenommen.

## Nächste Schritte

1. Mit wenigen echten Spektren prüfen, wie weit die Simulation trägt, und die Zählrate eichen.
2. Kamerabild (Größe, Farbe) als zweite Eingabe. Das Spektrum allein verrät nicht, ob ein schwaches Signal von einem
   kleinen Metallkorn oder von einem großen Kunststoffkorn kommt.
3. Häufigkeiten aus echtem Granulat in `foerderband.SCHROTT` eintragen.
4. Nickelschicht unter dem Gold ergänzen.
5. Massenanteile oder Schichtdicke statt Klassen vorhersagen (Regression).

## Lizenz

[MIT](LICENSE): Nutzung, Änderung und Weitergabe sind frei, ohne Gewähr.
