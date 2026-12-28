"""Zeichnet die drei Abbildungen aus den gespeicherten Ergebnissen.

    python abbildungen.py                    aus ergebnisse/
    python abbildungen.py --ausgabe ORDNER   aus einem anderen Ergebnisordner
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import foerderband as fb
from physik import KANAL_E

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "legend.fontsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})

ORDNER = Path(__file__).parent / "ergebnisse"
FARBE = {"cnn": "#0B5FA5", "rf": "#C4611A", "bayes": "#6B6B6B"}
STIL = {"cnn": ("o", "-"), "rf": ("s", "--"), "bayes": ("^", ":")}
NAME = {"cnn": "1D-CNN", "rf": "Random Forest", "bayes": "theoretische Grenze (soweit berechenbar)"}


def zahl(v, stellen=0):
    return f"{v:.{stellen}f}".replace(".", ",")


def spektren(ax_paare):
    """Erwartetes Spektrum (Linie) und eine einzelne 10-ms-Messung (Balken) je Kombination."""
    band, rng = fb.Foerderband(), np.random.default_rng(5)
    faelle = [("Cu", [1, 0, 0, 0, 0, 0]), ("Ta", [0, 1, 0, 0, 0, 0]),
              ("Au", [0, 0, 1, 0, 0, 0]), ("NdFeB", [0, 0, 0, .3, .69, .01])]
    for spalte, d_mm in enumerate((2.0, 0.3)):
        for zeile, (name, w) in enumerate(faelle):
            ax, d = ax_paare[zeile][spalte], d_mm / 10
            korn = band.anlage.korn(np.array([w]), np.array([2 / 3 * d]), np.array([np.pi / 4 * d**2]))
            rate = korn * band.skala * band._strahlgewicht(0.0, 0.0) + band.untergrund
            erwartet = band._detektor(rate, 0.010, rng)[0]
            e = KANAL_E / 1000
            ax.bar(e, rng.poisson(erwartet), width=0.02, color="#9BB8D3", label="eine Messung (10 ms, 20-eV-Kanäle)")
            ax.plot(e, erwartet, color="#12395B", lw=1, label="Erwartungswert")
            ax.set_xlim(3, 15)
            ax.set_ylim(0, None)
            ax.margins(y=0.08)
            ax.text(0.98, 0.92, name, transform=ax.transAxes, ha="right", va="top", weight="bold")
            if (zeile, spalte) == (2, 1):
                ax.annotate("Zn-Spuren\nim Band", (8.6, erwartet[(e > 8.5) & (e < 8.8)].max()), (5.2, 2.6),
                            va="center", ha="center", arrowprops=dict(arrowstyle="-", color="#6B6B6B", lw=0.8))
            ax.set_xticks([3, 6, 9, 12, 15])
            ax.set_ylabel("Zählungen" if spalte == 0 else "")
            if zeile == len(faelle) - 1:
                ax.set_xlabel("Photonenenergie (keV)")
            else:
                ax.tick_params(labelbottom=False)


def genauigkeit(achsen, daten):
    """Genauigkeit gegen Korngröße, ein Feld je Messzeit."""
    g = daten["groessen_mm"]
    x = np.arange(len(g) - 1)
    for ax, ms in zip(achsen, ("2 ms", "10 ms", "50 ms")):
        n = np.array(daten["folie"][ms]["n_je_groesse"])
        for k, dx in (("bayes", 0.0), ("rf", 0.1), ("cnn", -0.1)):
            p = np.array(daten["folie"][ms]["nach_groesse"][k])
            marke, linie = STIL[k]
            z = np.ones(len(p), bool)
            if k == "bayes":      # ab dort, wo ein Modell besser ist, ist die Näherung zu ungenau
                nach = daten["folie"][ms]["nach_groesse"]
                z = np.cumprod(p >= np.maximum(nach["cnn"], nach["rf"])).astype(bool)
            ax.errorbar((x + dx)[z], 100 * p[z], yerr=(196 * np.sqrt(p * (1 - p) / n))[z], color=FARBE[k],
                        marker=marke, ls=linie, ms=4.5, lw=1.4, elinewidth=1, label=NAME[k])
        ax.axhline(100 / len(daten["klassen"]), color="#8A8A8A", lw=1, zorder=0, label="Raten")
        ax.set_title(f"Messzeit {ms}")
        ax.set_xticks(x, [f"{zahl(a, 1)}–{zahl(b, 1)}" for a, b in zip(g, g[1:])], rotation=45, ha="right")
        ax.set_ylim(0, 103)
        ax.set_yticks(range(0, 101, 20))
        ax.grid(axis="y", color="#E4E4E4", lw=0.6)
        ax.set_axisbelow(True)
    achsen[0].set_ylabel("richtig klassifiziert (%)")
    achsen[1].set_xlabel("Korndurchmesser (mm)")


def verwechslung(ax, daten, roh, ms="10 ms", d_min=0.5):
    """Verwechslungsmatrix des CNN (Seed 0) für Körner ab d_min Millimeter."""
    m = roh[f"{ms}/durchmesser"] >= d_min
    y, p, kl = roh[f"{ms}/klasse"][m], roh[f"{ms}/cnn0"][m], daten["klassen"]
    c = np.zeros((len(kl), len(kl)))
    np.add.at(c, (y, p), 1)
    c = 100 * c / c.sum(1, keepdims=True)
    bild = ax.imshow(c, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(kl)):
        for j in range(len(kl)):
            ax.text(j, i, zahl(c[i, j]), ha="center", va="center", fontsize=10, color="white" if c[i, j] > 55 else "black")
    ax.set_xticks(range(len(kl)), kl, rotation=45, ha="right")
    ax.set_yticks(range(len(kl)), kl)
    ax.set_xlabel("vom CNN erkannt als")
    ax.set_ylabel("tatsächliches Material")
    return bild


def fig_spektren():
    fig, achsen = plt.subplots(4, 2, figsize=(7, 7), layout="constrained", sharex=True)
    spektren(achsen)
    achsen[0][0].set_title("Großes Korn (2 mm)")
    achsen[0][1].set_title("Kleines Korn (0,3 mm)")
    fig.legend(*achsen[0][0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return fig


def fig_genauigkeit(daten):
    fig, achsen = plt.subplots(1, 3, figsize=(8, 4.2), layout="constrained", sharey=True)
    genauigkeit(achsen, daten)
    fig.legend(*achsen[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return fig


def fig_verwechslung(daten, roh):
    fig, ax = plt.subplots(figsize=(6, 5.4), layout="constrained")
    bild = verwechslung(ax, daten, roh)
    ax.set_title("1D-CNN, Körner ab 0,5 mm, Messzeit 10 ms")
    fig.colorbar(bild, ax=ax, shrink=0.8, label="Anteil je Material (%)")
    return fig


def alle(ordner=ORDNER):
    """Liest die Ergebnisse aus ordner und speichert die Abbildungen dort."""
    ordner = Path(ordner)
    daten = json.loads((ordner / "ergebnisse.json").read_text())
    roh = np.load(ordner / "vorhersagen.npz")
    for name, fig in [("spektren", fig_spektren()), ("genauigkeit", fig_genauigkeit(daten)),
                      ("verwechslung", fig_verwechslung(daten, roh))]:
        fig.savefig(ordner / f"{name}.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ausgabe", metavar="ORDNER", default=ORDNER, help="Ordner mit ergebnisse.json")
    alle(p.parse_args().ausgabe)
