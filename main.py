"""Alles in einem Lauf: Daten simulieren, CNN und Random Forest trainieren, vergleichen.

    python main.py                    voller Lauf (auf 2 CPU-Kernen ca. 15 min) -> ergebnisse/
    python main.py --schnell          kleiner Probelauf (ca. 1 min) -> ergebnisse_schnell/
    python main.py --ausgabe ORDNER   Ergebnisse und Abbildungen in einen eigenen Ordner
    python main.py --abstand 1.5 3    statt des Hauptlaufs: Abstandsversuch für diese mittleren Abstände (cm)
    python main.py --schrott          statt des Hauptlaufs: vergoldete Körner, Fremdmaterial, seltene Wertstoffe
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import foerderband as fb
import modelle as mo
from physik import FOLIE, GUMMI

AUSGABE = Path(__file__).parent / "ergebnisse"
AUSGABE_SCHNELL = Path(__file__).parent / "ergebnisse_schnell"   # damit der Probelauf den vollen Lauf nicht überschreibt
MESSZEIT_TRAINING = (0.002, 0.05)          # 2 bis 50 ms: ein Modell für viele Bandtempi
MESSZEITEN_TEST = [0.002, 0.010, 0.050]
GROESSEN = [0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0]     # Klassengrenzen in mm


def differenz_ki(treffer_a, treffer_b, lauf, n=2000, seed=0):
    """Mittlere Differenz a - b mit 95-%-Intervall. Gezogen werden ganze Bandläufe,
    weil Körner desselben Laufs über ihre Nachbarn nicht unabhängig sind."""
    d = np.array([(treffer_a[lauf == l] - treffer_b[lauf == l]).mean() for l in np.unique(lauf)])
    zug = np.random.default_rng(seed).integers(len(d), size=(n, len(d)))
    return [float(d.mean()), *map(float, np.percentile(d[zug].mean(1), [2.5, 97.5]))]


def trainiere_modelle(band, groesse, epochen, seeds):
    """Trainiert ein CNN je Startwert und einen Random Forest auf demselben Band."""
    # Training, Validierung und Test sind getrennte Bandläufe mit eigenen Zufallszahlen
    train = fb.datensatz(band, groesse["train"], MESSZEIT_TRAINING, seed=1)
    val = fb.datensatz(band, groesse["val"], MESSZEIT_TRAINING, seed=2)
    netze, verlaeufe = [], []
    for s in range(seeds):
        netz, verlauf = mo.trainiere_cnn(train["spektrum"], train["klasse"], val["spektrum"],
                                         val["klasse"], len(band.klassen), epochen=epochen, seed=s)
        netze.append(netz)
        verlaeufe.append(verlauf)
        print(f"CNN Seed {s}: beste Validierung {max(v['val_genauigkeit'] for v in verlauf):.3f}", flush=True)
    rf = mo.trainiere_rf(train["spektrum"], train["klasse"])
    return netze, rf, {"verlauf": verlaeufe, "n_train": len(train["klasse"])}


def experiment(name, band_material, messzeiten, groesse, epochen, seeds):
    """Hauptversuch für ein Bandmaterial: CNN, Random Forest und Bayes-Näherung im Vergleich.

    Liefert die Kennzahlen je Messzeit, die Vorhersagen je Testkorn und das CNN mit Startwert 0.
    """
    band = fb.Foerderband(band_material)
    n_kl = len(fb.KLASSEN)
    print(f"\n=== {name}: Untergrund {band.untergrund.sum():,.0f} Zählungen/s", flush=True)
    netze, rf, bericht = trainiere_modelle(band, groesse, epochen, seeds)
    rohdaten = {}
    for t in messzeiten:
        test = fb.datensatz(band, groesse["test"], t, seed=3)
        vorlagen = fb.datensatz(band, groesse["vorlagen"], t, seed=4, rauschen=False)
        y = test["klasse"]
        vorhersage = {f"cnn{s}": mo.cnn_wahrscheinlichkeit(m, test["spektrum"]).argmax(1)
                      for s, m in enumerate(netze)}
        vorhersage["rf"] = mo.rf_wahrscheinlichkeit(rf, test["spektrum"]).argmax(1)
        for k, schritt in (("bayes", 1), ("bayes_halb", 2)):      # halbe Vorlagenzahl: Konvergenztest
            vorhersage[k] = mo.bayes_wahrscheinlichkeit(
                test["spektrum"], vorlagen["spektrum"][::schritt], vorlagen["klasse"][::schritt], n_kl).argmax(1)
        treffer = {k: (v == y).astype(float) for k, v in vorhersage.items()}
        treffer["cnn"] = np.mean([treffer[f"cnn{s}"] for s in range(seeds)], axis=0)
        ms = f"{t * 1e3:g} ms"
        fach = np.digitize(test["durchmesser"], GROESSEN[1:-1])
        bericht[ms] = {
            "n_test": len(y),
            "genauigkeit": {k: float(v.mean()) for k, v in treffer.items()},
            "cnn_minus_rf": differenz_ki(treffer["cnn"], treffer["rf"], test["lauf"]),
            "bayes_minus_cnn": differenz_ki(treffer["bayes"], treffer["cnn"], test["lauf"]),
            "n_je_groesse": np.bincount(fach, minlength=len(GROESSEN) - 1).tolist(),
            "nach_groesse": {k: [float(treffer[k][fach == g].mean()) for g in range(len(GROESSEN) - 1)]
                             for k in ("cnn", "rf", "bayes", "bayes_halb")},
            "koerner_pro_s_und_spur": float(fb.MESSFENSTER / t / test["laenge"].mean()),
        }
        for k in ("klasse", "durchmesser", "lauf"):
            rohdaten[f"{ms}/{k}"] = test[k]
        for k, v in vorhersage.items():
            rohdaten[f"{ms}/{k}"] = v
        g = bericht[ms]["genauigkeit"]
        print(f"{ms:>6}: CNN {g['cnn']:.3f}  RF {g['rf']:.3f}  Bayes-Näherung {g['bayes']:.3f}", flush=True)
    return bericht, rohdaten, netze[0]


def abstandsversuch(abstand, groesse, epochen, seeds):
    """Was bringt es, Körner zu vereinzeln, und was kostet es an Durchsatz?

    Trainiert CNN und Random Forest für einen mittleren Abstand (cm) neu. "cnn_fest" ist zum Vergleich
    das gespeicherte CNN des vollen Laufs (Startwert 0, trainiert bei 1,5 cm), hier nicht neu trainiert.
    Die Testkörner sind bei jedem Abstand dieselben (seed=3), nur ihre Lage auf dem Band ändert sich.
    """
    band = fb.Foerderband(FOLIE, abstand)
    fest = mo.SpektrenCNN(len(fb.KLASSEN)).to(mo.GERAET)
    fest.load_state_dict(torch.load(AUSGABE / "cnn.pt", map_location=mo.GERAET))
    print(f"\n=== Mittlerer Abstand {abstand:g} cm", flush=True)
    netze, rf, bericht = trainiere_modelle(band, groesse, epochen, seeds)
    bericht["abstand_cm"] = abstand
    for t in MESSZEITEN_TEST:
        test = fb.datensatz(band, groesse["test"], t, seed=3)
        richtig = lambda p: (p.argmax(1) == test["klasse"]).astype(float)
        je_seed = [richtig(mo.cnn_wahrscheinlichkeit(m, test["spektrum"])) for m in netze]
        treffer = {"cnn": np.mean(je_seed, axis=0),
                   "cnn_fest": richtig(mo.cnn_wahrscheinlichkeit(fest, test["spektrum"])),
                   "rf": richtig(mo.rf_wahrscheinlichkeit(rf, test["spektrum"]))}
        fach = np.digitize(test["durchmesser"], GROESSEN[1:-1])
        ms = f"{t * 1e3:g} ms"
        bericht[ms] = {
            "genauigkeit": {k: float(v.mean()) for k, v in treffer.items()},
            "cnn_je_seed": [float(v.mean()) for v in je_seed],
            "cnn_ki": differenz_ki(treffer["cnn"], np.zeros(len(fach)), test["lauf"])[1:],
            "cnn_minus_rf": differenz_ki(treffer["cnn"], treffer["rf"], test["lauf"]),
            "cnn_minus_fest": differenz_ki(treffer["cnn"], treffer["cnn_fest"], test["lauf"]),
            "nach_groesse": {k: [float(v[fach == g].mean()) for g in range(len(GROESSEN) - 1)]
                             for k, v in treffer.items()},
            "koerner_pro_s_und_spur": float(fb.MESSFENSTER / t / test["laenge"].mean()),
        }
        g = bericht[ms]["genauigkeit"]
        print(f"{ms:>6}: CNN {g['cnn']:.3f}  nicht neu trainiert {g['cnn_fest']:.3f}  RF {g['rf']:.3f}  "
              f"{bericht[ms]['koerner_pro_s_und_spur']:.1f} Körner/s", flush=True)
    return bericht


def quote_ki(zaehler, nenner, lauf, n=2000, seed=0):
    """Anteil zaehler/nenner mit 95-%-Intervall, gezogen werden wie in differenz_ki ganze Bandläufe."""
    z, m = (np.bincount(lauf, weights=np.asarray(a, float)) for a in (zaehler, nenner))
    zug = np.random.default_rng(seed).integers(len(z), size=(n, len(z)))
    oben, unten = z[zug].sum(1), m[zug].sum(1)
    if not m.sum():
        return [None, None, None]                       # nie vorhergesagt: Precision nicht definiert
    return [float(z.sum() / m.sum()), *map(float, np.percentile((oben / np.maximum(unten, 1e-9))[unten > 0], [2.5, 97.5]))]


def precision_recall(vorhersagen, y, lauf, klassen):
    """Precision und Recall je Klasse, zusammengefasst über die Startwerte."""
    p, yy, ll = np.concatenate(vorhersagen), np.tile(y, len(vorhersagen)), np.tile(lauf, len(vorhersagen))
    return {k: {"precision": quote_ki((p == i) & (yy == i), p == i, ll),
                "recall": quote_ki((p == i) & (yy == i), yy == i, ll)} for i, k in enumerate(klassen)}


def goldschwelle(q_gold, ist_gold, precision):
    """Kleinste Schwelle für die Gold-Wahrscheinlichkeit, bei der die geforderte Precision noch erreicht wird."""
    reihe = np.argsort(-q_gold)
    treffer = np.cumsum(ist_gold[reihe])
    gut = np.flatnonzero(treffer / np.arange(1, len(reihe) + 1) >= precision)
    return float(q_gold[reihe][gut[-1]]) if len(gut) else np.inf


def schrottversuch(groesse, epochen, seeds, messzeit=0.010, precision_gold=0.8):
    """Wie gut ist die Sortierung, wenn Körner vergoldet sind, Fremdmaterial mitfährt und Wertstoffe selten sind?

    Trainiert wird mit gleich häufigen Klassen, getestet zusätzlich im Mengenverhältnis fb.SCHROTT. Verfahren:
    alt         gespeichertes CNN des vollen Laufs, kennt nur die acht alten Klassen
    neu         neu trainiertes CNN mit den Klassen "Cu vergoldet" und "Sonstiges"
    neu_prior   dasselbe Netz, Wahrscheinlichkeiten auf die Häufigkeiten in fb.SCHROTT umgerechnet
    neu_gold    wie neu_prior, aber "Au" gilt schon ab einer Schwelle, die auf eigenen Bandläufen (seed=6) so
                gewählt wird, dass dort der Anteil `precision_gold` der als Au sortierten Körner Gold ist
    rf_prior    Random Forest, ebenfalls umgerechnet
    Die Schwelle hängt von der Korngröße ab (alle oder ab 1 mm), das setzt eine Kamera voraus.
    """
    klassen, n_alt = fb.KLASSEN_SCHROTT, len(fb.KLASSEN)
    alt = mo.SpektrenCNN(n_alt).to(mo.GERAET)
    alt.load_state_dict(torch.load(AUSGABE / "cnn.pt", map_location=mo.GERAET))
    netze, rf, bericht = trainiere_modelle(fb.Foerderband(klassen=klassen), groesse, epochen, seeds)
    bericht.update(klassen=klassen, haeufigkeit=fb.SCHROTT, messzeit_ms=messzeit * 1e3, precision_gold=precision_gold)
    prior = np.array([fb.SCHROTT[k] for k in klassen])

    def umgerechnet(p):                                 # Bayes: Training war gleich verteilt
        q = p * prior
        return q / q.sum(1, keepdims=True)

    # 1. Gleich häufige Klassen: Was hält das alte Netz von Körnern, die es nicht kennt? Was kann das neue?
    test = fb.datensatz(fb.Foerderband(klassen=klassen), groesse["test"], messzeit, seed=3)
    y, gross = test["klasse"], test["durchmesser"] >= 1
    p_alt = mo.cnn_wahrscheinlichkeit(alt, test["spektrum"]).argmax(1)
    p_neu = [mo.cnn_wahrscheinlichkeit(m, test["spektrum"]).argmax(1) for m in netze]
    p_rf = mo.rf_wahrscheinlichkeit(rf, test["spektrum"]).argmax(1)

    def verteilung(p, auswahl):
        return dict(zip(klassen, (np.bincount(p[auswahl], minlength=len(klassen)) / auswahl.sum()).tolist()))

    bericht["gleich_haeufig"] = {
        "n_test": len(y),
        "cnn": float(np.mean([(p == y).mean() for p in p_neu])), "rf": float((p_rf == y).mean()),
        "cnn_ab_1mm": float(np.mean([(p == y)[gross].mean() for p in p_neu])),
        "verwechslung_ab_1mm": [np.mean([list(verteilung(p, gross & (y == i)).values()) for p in p_neu], 0).tolist()
                                for i in range(len(klassen))]}
    bericht["altes_netz_ab_1mm"] = {m: verteilung(p_alt, gross & (test["material"] == m))
                                    for m in ["Cu vergoldet", *fb.SONSTIGES]}
    schicht = test["goldschicht"]
    grenzen = np.geomspace(*np.array(fb.GOLDSCHICHT) * 1e4, 5)
    bericht["nach_goldschicht_ab_1mm"] = [
        {"von_um": float(a), "bis_um": float(b), "n": int(m.sum()), "altes_netz": verteilung(p_alt, m),
         "neues_netz": {k: float(np.mean([verteilung(p, m)[k] for p in p_neu])) for k in klassen}}
        for a, b in zip(grenzen, grenzen[1:]) for m in [gross & (schicht > a) & (schicht <= b)]]

    # 2. Mengenverhältnis wie in fb.SCHROTT, auch bei den Nachbarkörnern
    band = fb.Foerderband(klassen=klassen, haeufigkeit=fb.SCHROTT)
    eich = fb.datensatz(band, groesse["schrott"], messzeit, seed=6)      # nur um die Goldschwelle zu wählen
    q_eich = [umgerechnet(mo.cnn_wahrscheinlichkeit(m, eich["spektrum"])) for m in netze]
    au, eich_au = klassen.index("Au"), eich["klasse"] == klassen.index("Au")
    test = fb.datensatz(band, groesse["schrott"], messzeit, seed=5)
    y, lauf = test["klasse"], test["lauf"]
    p_cnn = [mo.cnn_wahrscheinlichkeit(m, test["spektrum"]) for m in netze]
    q_cnn = [umgerechnet(p) for p in p_cnn]
    verfahren = {
        "alt": [mo.cnn_wahrscheinlichkeit(alt, test["spektrum"]).argmax(1)],
        "neu": [p.argmax(1) for p in p_cnn],
        "neu_prior": [q.argmax(1) for q in q_cnn],
        "rf_prior": [umgerechnet(mo.rf_wahrscheinlichkeit(rf, test["spektrum"])).argmax(1)]}
    bericht["schrott"] = {"n_test": len(y), "n_je_klasse": np.bincount(y, minlength=len(klassen)).tolist()}
    for name, d_min in (("alle", 0), ("ab_1mm", 1)):
        auswahl, ea = test["durchmesser"] >= d_min, eich["durchmesser"] >= d_min
        schwellen = [goldschwelle(q[ea][:, au], eich_au[ea], precision_gold) for q in q_eich]
        verfahren["neu_gold"] = []
        for q, s in zip(q_cnn, schwellen):
            ohne_gold = np.where(np.arange(len(klassen)) == au, -1, q).argmax(1)
            verfahren["neu_gold"].append(np.where(q[:, au] >= s, au, ohne_gold))
        bericht["schrott"][name] = {
            v: {"genauigkeit": float(np.mean([(p == y)[auswahl].mean() for p in ps])),
                "als_gold_sortiert": [int((p[auswahl] == au).sum()) for p in ps],
                "klassen": precision_recall([p[auswahl] for p in ps], y[auswahl], lauf[auswahl], klassen)}
            for v, ps in verfahren.items()}
        bericht["schrott"][name]["neu_gold"]["schwelle"] = [None if np.isinf(s) else s for s in schwellen]
        for v, b in bericht["schrott"][name].items():
            g = b["klassen"]["Au"]
            print(f"{name:>7} {v:>10}: Genauigkeit {b['genauigkeit']:.3f}  Au Precision {g['precision'][0]}  "
                  f"Recall {g['recall'][0]}  sortiert {b['als_gold_sortiert']}", flush=True)
    return bericht, netze[0]


def main(schnell=False, ausgabe=None, abstaende=None, schrott=False):
    """Rechnet alles und gibt den Ordner zurück, in dem die Ergebnisse liegen."""
    ausgabe = Path(ausgabe or (AUSGABE_SCHNELL if schnell else AUSGABE))
    ausgabe.mkdir(parents=True, exist_ok=True)
    gross = dict(train=120, val=20, test=40, vorlagen=320)       # Zahl der Läufe à 250 Körner
    klein = dict(train=16, val=4, test=8, vorlagen=20)
    g, epochen, seeds = (klein, 4, 1) if schnell else (gross, 12, 3)
    if abstaende:                              # eine Datei je Abstand, so können sie parallel laufen
        for cm in abstaende:
            bericht = abstandsversuch(cm, g, epochen, seeds)
            (ausgabe / f"abstand_{cm:g}cm.json").write_text(json.dumps(bericht, indent=1))
        return ausgabe
    if schrott:                                # zehn statt acht Klassen, daher mehr Trainingskörner
        g = dict(g, train=g["train"] * 5 // 4, schrott=g["test"] * 4)
        bericht, netz = schrottversuch(g, epochen, seeds)
        (ausgabe / "schrott.json").write_text(json.dumps(bericht, indent=1, ensure_ascii=False))
        torch.save(netz.state_dict(), ausgabe / "cnn_schrott.pt")
        return ausgabe
    folie, roh, netz = experiment("Dünne Folie", FOLIE, MESSZEITEN_TEST, g, epochen, seeds)
    gummi, _, _ = experiment("Gummiband", GUMMI, [0.010], g, epochen, 1)
    ergebnis = {"klassen": fb.KLASSEN, "groessen_mm": GROESSEN, "folie": folie, "gummi": gummi}
    (ausgabe / "ergebnisse.json").write_text(json.dumps(ergebnis, indent=1, ensure_ascii=False))
    np.savez_compressed(ausgabe / "vorhersagen.npz", **roh)
    torch.save(netz.state_dict(), ausgabe / "cnn.pt")
    return ausgabe


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--schnell", action="store_true", help="kleiner Probelauf")
    p.add_argument("--ausgabe", metavar="ORDNER", help="Zielordner (sonst ergebnisse/ bzw. ergebnisse_schnell/)")
    p.add_argument("--abstand", metavar="CM", type=float, nargs="+", help="Abstandsversuch statt des Hauptlaufs")
    p.add_argument("--schrott", action="store_true", help="Schrottversuch statt des Hauptlaufs")
    a = p.parse_args()
    if a.schrott and a.abstand:
        p.error("--schrott und --abstand bitte einzeln starten")
    ordner = main(a.schnell, a.ausgabe, a.abstand, a.schrott)
    import abbildungen
    (abbildungen.abstand if a.abstand else abbildungen.schrott if a.schrott else abbildungen.alle)(ordner)
    print(f"\nGespeichert in {ordner}")
