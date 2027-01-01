"""Zeichnet die Abbildungen aus den gespeicherten Ergebnissen.

    python abbildungen.py                    aus ergebnisse/
    python abbildungen.py --ausgabe ORDNER   aus einem anderen Ergebnisordner
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import foerderband as fb
from physik import ELEMENTE, KANAL_E

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "legend.fontsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})

ORDNER = Path(__file__).parent / "ergebnisse"
FARBE = {"cnn": "#0B5FA5", "rf": "#C4611A", "bayes": "#6B6B6B"}
STIL = {"cnn": ("o", "-"), "rf": ("s", "--"), "bayes": ("^", ":")}
FARBE_ZEIT = {"2 ms": "#84b9f3", "10 ms": "#2370cd", "50 ms": "#0f4a96"}     # hell -> dunkel: länger gemessen
NAME = {"cnn": "1D-CNN", "rf": "Random Forest", "bayes": "theoretische Grenze (soweit berechenbar)"}


def zahl(v, stellen=0):
    return f"{v:.{stellen}f}".replace(".", ",")


def spektren(ax_paare):
    """Erwartetes Spektrum (Linie) und eine einzelne 10-ms-Messung (Balken) je Kombination."""
    band, rng = fb.Foerderband(), np.random.default_rng(5)
    faelle = [("Cu", {"Cu": 1}), ("Ta", {"Ta": 1}), ("Au", {"Au": 1}), ("NdFeB", {"Nd": .3, "Fe": .69, "B": .01})]
    for spalte, d_mm in enumerate((2.0, 0.3)):
        for zeile, (name, w) in enumerate(faelle):
            ax, d = ax_paare[zeile][spalte], d_mm / 10
            korn = band.anlage.korn(np.array([[w.get(e, 0.0) for e in ELEMENTE]]), np.array([2 / 3 * d]), np.array([np.pi / 4 * d**2]))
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


def abstand_und_durchsatz(links, rechts, versuche):
    """CNN-Genauigkeit gegen den mittleren Abstand und gegen den Durchsatz, je Messzeit eine Linie."""
    cm = [v["abstand_cm"] for v in versuche]
    for ms, farbe in FARBE_ZEIT.items():
        p = 100 * np.array([v[ms]["genauigkeit"]["cnn"] for v in versuche])
        fest = 100 * np.array([v[ms]["genauigkeit"]["cnn_fest"] for v in versuche])
        ki = 100 * np.array([v[ms]["cnn_ki"] for v in versuche]).T
        durchsatz = [v[ms]["koerner_pro_s_und_spur"] for v in versuche]
        for ax, x in ((links, cm), (rechts, durchsatz)):
            ax.errorbar(x, p, yerr=abs(ki - p), color=farbe, marker="o", ms=6, lw=2, elinewidth=1,
                        label=f"Messzeit {ms}")
        links.plot(cm, fest, color=farbe, marker="o", mfc="white", ms=5, lw=1.2, ls="--")
        links.annotate(ms, (cm[-1], p[-1]), (9, 0), textcoords="offset points", va="center")
        if ms == "10 ms":                               # Abstände nur an einer Linie anschreiben
            for a, x, y in zip(cm, durchsatz, p):
                rechts.annotate(f"{zahl(a, 1 if a % 1 else 0)} cm", (x, y), (6, 4), textcoords="offset points",
                                ha="left", va="bottom", fontsize=9)
    links.plot([], [], color="#6B6B6B", marker="o", mfc="white", ms=5, lw=1.2, ls="--",
               label="bei 1,5 cm trainiert, nicht neu")
    links.set_xlabel("mittlerer Abstand der Körner (cm)")
    links.set_ylabel("richtig klassifiziert (%)")
    links.set_xticks(cm, [zahl(a, 1 if a % 1 else 0) for a in cm])
    links.set_xlim(right=max(cm) * 1.12)
    rechts.set_xscale("log")
    rechts.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    rechts.minorticks_off()
    rechts.set_xlabel("Körner pro Sekunde und Spur")
    for ax in (links, rechts):
        ax.grid(axis="y", color="#E4E4E4", lw=0.6)
        ax.set_axisbelow(True)


def fig_abstand(versuche):
    fig, achsen = plt.subplots(1, 2, figsize=(8, 4.4), layout="constrained", sharey=True)
    abstand_und_durchsatz(*achsen, versuche)
    achsen[0].set_title("Mehr Abstand: bessere Erkennung")
    achsen[1].set_title("Der Preis: weniger Durchsatz")
    marken, namen = achsen[0].get_legend_handles_labels()
    fig.legend(marken[1:] + marken[:1], namen[1:] + namen[:1], loc="outside lower center", ncols=2)
    return fig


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


def fig_schrott(daten):
    """Links: Wofür hält das alte CNN vergoldete Körner? Rechts: Precision und Recall für reines Gold."""
    fig, (links, rechts) = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained", width_ratios=[1.15, 1])
    gruppen = [("Cu", ["Cu"], "#C4611A"), ("Cu-Au", ["Cu-Au"], "#E3B04B"), ("Au", ["Au"], "#8A6A00"),
               ("andere", None, "#C9C9C9")]
    schichten = daten["nach_goldschicht_ab_1mm"]
    unten = np.zeros(len(schichten))
    for name, klassen, farbe in gruppen:
        klassen = klassen or [k for k in daten["klassen"] if k not in ("Cu", "Cu-Au", "Au")]
        p = np.array([100 * sum(b["altes_netz"][k] for k in klassen) for b in schichten])
        links.bar(range(len(p)), p, 0.6, unten, color=farbe, edgecolor="white", lw=1.5, label=name)
        for i, (v, u) in enumerate(zip(p, unten)):
            if v >= 8:
                links.text(i, u + v / 2, zahl(v), ha="center", va="center", fontsize=9,
                           color="white" if name in ("Cu", "Au") else "black")
        unten += p
    links.set_xticks(range(len(schichten)), [f"{zahl(b['von_um'], 1)}–{zahl(b['bis_um'], 1)}" for b in schichten])
    links.set_xlabel("Dicke der Goldschicht auf Kupfer (µm)")
    links.set_ylabel("erkannt als (%)")
    links.set_ylim(0, 100)
    links.set_title("Altes CNN: Vergoldetes Kupfer\ngeht als Goldlegierung oder Gold durch")
    fig.legend(*links.get_legend_handles_labels(), loc="outside lower left", ncols=4)

    zeilen = [("alt", "altes CNN"), ("neu", "neu trainiert"), ("neu_prior", "neu + Häufigkeiten"),
              ("neu_gold", "neu + Goldschwelle")]
    for i, (v, _) in enumerate(zeilen):
        for groesse, dy, farbe, name in (("alle", -0.13, "#84b9f3", "alle Körner"), ("ab_1mm", 0.13, "#0f4a96", "ab 1 mm")):
            au = daten["schrott"][groesse][v]["klassen"]["Au"]
            m, u, o = au["precision"]
            rechts.text(1.17, i + dy, f"{zahl(100 * au['recall'][0])} %", transform=rechts.get_yaxis_transform(),
                        ha="right", va="center", fontsize=9)
            if m is None:
                continue
            rechts.errorbar(100 * m, i + dy, xerr=[[100 * max(m - u, 0)], [100 * max(o - m, 0)]], color=farbe, marker="o", ms=7, ls="none",
                            elinewidth=1.5, clip_on=False, label=name if i == 0 else None)
    rechts.set_yticks(range(len(zeilen)), [z[1] for z in zeilen])
    rechts.set_ylim(len(zeilen) - 0.5, -0.5)
    rechts.text(1.17, 1.0, "gefunden", transform=rechts.transAxes, ha="right", va="bottom", fontsize=9)
    rechts.set_xlim(0, 100)
    rechts.grid(axis="x", color="#E4E4E4", lw=0.6)
    rechts.set_axisbelow(True)
    rechts.set_xlabel("davon wirklich reines Gold (%)")
    rechts.set_title("Als „Au“ sortierte Körner im\nangenommenen Schrottgemisch")
    fig.legend(*rechts.get_legend_handles_labels(), loc="outside lower right", ncols=2)
    return fig


def schrott(ordner=ORDNER):
    """Zeichnet den Schrottversuch aus schrott.json."""
    fig = fig_schrott(json.loads((Path(ordner) / "schrott.json").read_text()))
    fig.savefig(Path(ordner) / "schrott.png", dpi=200)
    plt.close(fig)


def alle(ordner=ORDNER):
    """Liest die Ergebnisse aus ordner und speichert die Abbildungen dort."""
    ordner = Path(ordner)
    daten = json.loads((ordner / "ergebnisse.json").read_text())
    roh = np.load(ordner / "vorhersagen.npz")
    for name, fig in [("spektren", fig_spektren()), ("genauigkeit", fig_genauigkeit(daten)),
                      ("verwechslung", fig_verwechslung(daten, roh))]:
        fig.savefig(ordner / f"{name}.png", dpi=200)
        plt.close(fig)
    if list(ordner.glob("abstand_*cm.json")):
        abstand(ordner)
    if (ordner / "schrott.json").exists():
        schrott(ordner)


def abstand(ordner=ORDNER):
    """Zeichnet den Abstandsversuch aus allen abstand_*cm.json im Ordner."""
    versuche = [json.loads(d.read_text()) for d in Path(ordner).glob("abstand_*cm.json")]
    fig = fig_abstand(sorted(versuche, key=lambda v: v["abstand_cm"]))
    fig.savefig(Path(ordner) / "abstand.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ausgabe", metavar="ORDNER", default=ORDNER, help="Ordner mit ergebnisse.json")
    alle(p.parse_args().ausgabe)
