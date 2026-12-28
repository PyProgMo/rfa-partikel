"""Alles in einem Lauf: Daten simulieren, CNN und Random Forest trainieren, vergleichen.

    python main.py                    voller Lauf (auf 2 CPU-Kernen ca. 15 min) -> ergebnisse/
    python main.py --schnell          kleiner Probelauf (ca. 1 min) -> ergebnisse_schnell/
    python main.py --ausgabe ORDNER   Ergebnisse und Abbildungen in einen eigenen Ordner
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


def experiment(name, band_material, messzeiten, groesse, epochen, seeds):
    band = fb.Foerderband(band_material)
    n_kl = len(fb.KLASSEN)
    print(f"\n=== {name}: Untergrund {band.untergrund.sum():,.0f} Zählungen/s", flush=True)
    # Training, Validierung und Test sind getrennte Bandläufe mit eigenen Zufallszahlen
    train = fb.datensatz(band, groesse["train"], MESSZEIT_TRAINING, seed=1)
    val = fb.datensatz(band, groesse["val"], MESSZEIT_TRAINING, seed=2)
    netze, verlaeufe = [], []
    for s in range(seeds):
        netz, verlauf = mo.trainiere_cnn(train["spektrum"], train["klasse"], val["spektrum"],
                                         val["klasse"], n_kl, epochen=epochen, seed=s)
        netze.append(netz)
        verlaeufe.append(verlauf)
        print(f"CNN Seed {s}: beste Validierung {max(v['val_genauigkeit'] for v in verlauf):.3f}", flush=True)
    rf = mo.trainiere_rf(train["spektrum"], train["klasse"])

    bericht, rohdaten = {"verlauf": verlaeufe, "n_train": len(train["klasse"])}, {}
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


def main(schnell=False, ausgabe=None):
    """Rechnet alles und gibt den Ordner zurück, in dem die Ergebnisse liegen."""
    ausgabe = Path(ausgabe or (AUSGABE_SCHNELL if schnell else AUSGABE))
    ausgabe.mkdir(parents=True, exist_ok=True)
    gross = dict(train=120, val=20, test=40, vorlagen=320)       # Zahl der Läufe à 250 Körner
    klein = dict(train=16, val=4, test=8, vorlagen=20)
    g, epochen, seeds = (klein, 4, 1) if schnell else (gross, 12, 3)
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
    a = p.parse_args()
    ordner = main(a.schnell, a.ausgabe)
    import abbildungen
    abbildungen.alle(ordner)
    print(f"\nGespeichert in {ordner}")
