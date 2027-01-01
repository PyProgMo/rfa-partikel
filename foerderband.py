"""Förderband: Körner fahren in einer Spur unter dem Röntgenstrahl durch.

Pro Korn entsteht ein Spektrum. Eine (hier nicht simulierte) Kamera sagt, wann das Korn
da ist, und startet die Messung. Nachbarkörner im Strahl verfälschen das Spektrum.
"""
import numpy as np
from scipy.special import erf

from physik import DE, E0, ELEMENTE, FOLIE, KANAL_E, N_KANAL, Roentgenanlage

# --- Annahmen (hier drehen) ----------------------------------------------------------------
MESSFENSTER = 0.5            # cm Bandweg pro Messung
STRAHL_FWHM = 0.4            # cm, Durchmesser des Röntgenflecks
ABSTAND = 1.5                # cm, mittlerer freier Abstand zwischen zwei Körnern
QUERVERSATZ = 0.05           # cm, Streuung quer zur Laufrichtung
KORN_MIN, KORN_MAX = 0.01, 0.30   # cm: 0,1 bis 3 mm
REFERENZRATE = 50_000        # Zählrate (1/s) eines 1-mm-Kupferkorns in der Strahlmitte

DUNKELRATE = 100.0           # Fehlzählungen ohne Photon (1/s), über alle Kanäle
TOTZEIT = 1e-6               # s, Verluste bei hoher Rate
PULSAUFLOESUNG = 100e-9      # s, zwei Photonen in dieser Zeit zählen als eines (Pile-up)
DRIFT = 0.001                # Streuung der Energieskala von Messung zu Messung (0,1 %)

SIGMA = STRAHL_FWHM / 2.355

# Klassen: vier reine Metalle und vier Mischungen, wie sie in Elektronik vorkommen
KLASSEN = ["Cu", "Ta", "Au", "Nd", "Cu-Au", "Cu-Ta", "Ta-Au", "NdFeB"]

# --- Schrottversuch: vergoldetes Kupfer, Fremdmaterial und ungleiche Häufigkeiten -------------
GOLDSCHICHT = (0.1e-4, 5e-4)     # cm: 0,1 bis 5 µm Gold auf Kupfer, log-gleichverteilt (Annahme)
SONSTIGES = {                    # Massenanteile, jedes Material gleich häufig (Annahme)
    "Stahl": {"Fe": 0.70, "Cr": 0.19, "Ni": 0.11},
    "Messing": {"Cu": 0.63, "Zn": 0.37},
    "Lot bleihaltig": {"Sn": 0.63, "Pb": 0.37},
    "Lot bleifrei": {"Sn": 0.995, "Cu": 0.005},                      # ohne Ag
    "Aluminium": {"Al": 1.0},
    "Glas": {"Si": 0.252, "Al": 0.074, "Ca": 0.157, "O": 0.517},     # E-Glas aus Leiterplatten, ohne B und Mg
    "Kunststoff": {"C": 0.95, "O": 0.05},                            # ohne H, streut dadurch etwas zu schwach
}
KLASSEN_SCHROTT = KLASSEN + ["Cu vergoldet", "Sonstiges"]
# Anteil der Klassen an der Zahl der Körner. FREI GEWÄHLT, um seltene Wertstoffe nachzubilden, nicht gemessen.
SCHROTT = {"Cu": 0.25, "Ta": 0.01, "Au": 0.005, "Nd": 0.001, "Cu-Au": 0.01, "Cu-Ta": 0.002, "Ta-Au": 0.002,
           "NdFeB": 0.02, "Cu vergoldet": 0.05, "Sonstiges": 0.65}


def zusammensetzung(klasse, rng):
    """Massenanteile in der Reihenfolge von physik.ELEMENTE."""
    w = dict.fromkeys(ELEMENTE, 0.0)
    if klasse == "Cu vergoldet":                        # nur der Kern, die Schicht kommt in Foerderband.lauf dazu
        w["Cu"] = 1.0
    elif klasse in SONSTIGES:
        w.update(SONSTIGES[klasse])
    elif klasse == "NdFeB":                               # Magnet: Nd2Fe14B mit etwas Streuung
        w["Nd"], w["B"] = rng.uniform(0.27, 0.33), 0.01
        w["Fe"] = 1 - w["Nd"] - w["B"]
    elif "-" in klasse:                                 # Zweistoffmischung, 10 bis 90 Gew.-%
        a, b = klasse.split("-")
        w[a] = rng.uniform(0.10, 0.90)
        w[b] = 1 - w[a]
    else:
        w[klasse] = 1.0
    return [w[e] for e in ELEMENTE]


class Foerderband:
    """Eine Spur Körner unter dem Strahl. band: Material aus physik, abstand: mittlerer freier Abstand (cm).

    klassen: Liste der Materialien; haeufigkeit: ihre Anteile als Dictionary, sonst alle gleich häufig.
    """

    def __init__(self, band=FOLIE, abstand=ABSTAND, klassen=KLASSEN, haeufigkeit=None):
        self.abstand, self.klassen = abstand, klassen
        self.haeufigkeit = None if haeufigkeit is None else np.array([haeufigkeit[k] for k in klassen])
        self.anlage = Roentgenanlage(band)
        kupfer = np.eye(len(ELEMENTE))[:1]
        referenz = self.anlage.korn(kupfer, np.array([0.1 * 2 / 3]), np.array([np.pi / 4 * 0.1**2]))
        self.skala = REFERENZRATE / referenz.sum()      # Rechengröße -> Zählungen pro Sekunde
        self.untergrund = self.anlage.band * 2 * np.pi * SIGMA**2 * self.skala + DUNKELRATE / N_KANAL

    def _strahlgewicht(self, dx, y):
        """Mittlere Beleuchtung im Messfenster, wenn ein Korn um dx (cm) versetzt liegt."""
        a, b = (dx - MESSFENSTER / 2) / SIGMA, (dx + MESSFENSTER / 2) / SIGMA
        laengs = SIGMA * np.sqrt(np.pi / 2) * (erf(b / np.sqrt(2)) - erf(a / np.sqrt(2))) / MESSFENSTER
        return laengs * np.exp(-0.5 * (y / SIGMA) ** 2)

    def lauf(self, n, messzeit, rng, rauschen=True):
        """Ein Bandabschnitt mit n Körnern und fester Messzeit (s) pro Korn.

        rauschen=False liefert die erwarteten Zählungen statt gewürfelter (für die Bayes-Grenze).
        """
        if self.haeufigkeit is None:
            klasse = rng.integers(len(self.klassen), size=n)
        else:
            klasse = rng.choice(len(self.klassen), size=n, p=self.haeufigkeit)
        material = np.array(self.klassen, dtype=object)[klasse]      # bei "Sonstiges" das genaue Material
        if "Sonstiges" in self.klassen:
            fremd = rng.integers(len(SONSTIGES), size=n)
            material = np.where(material == "Sonstiges", np.array(list(SONSTIGES), dtype=object)[fremd], material)
        anteile = np.array([zusammensetzung(m, rng) for m in material])
        d = np.exp(rng.uniform(np.log(KORN_MIN), np.log(KORN_MAX), n))
        form_f, form_d = rng.uniform(0.7, 1.3, n), rng.uniform(0.6, 1.4, n)   # unrunde Körner
        dicke, flaeche = 2 / 3 * d * form_d, np.pi / 4 * d**2 * form_f
        rate = self.anlage.korn(anteile, dicke, flaeche)
        gold = np.zeros(n)
        if "Cu vergoldet" in self.klassen:
            j = np.flatnonzero(material == "Cu vergoldet")
            gold[j] = np.exp(rng.uniform(*np.log(GOLDSCHICHT), n))[j]
            if len(j):
                au = np.tile(np.eye(len(ELEMENTE))[ELEMENTE.index("Au")], (len(j), 1))
                rate[j] = self.anlage.korn(anteile[j], dicke[j], flaeche[j], schicht=(au, gold[j]))
        rate = rate * self.skala

        luecke = (d[1:] + d[:-1]) / 2 + rng.exponential(self.abstand, n - 1)
        x = np.r_[0, np.cumsum(luecke)]
        y = rng.normal(0, QUERVERSATZ, n)
        erwartet = np.tile(self.untergrund, (n, 1))
        for versatz in range(-3, 4):                    # das Korn selbst und je 3 Nachbarn
            j = np.arange(n) + versatz
            ok = (j >= 0) & (j < n)
            g = self._strahlgewicht(x[j[ok]] - x[ok], y[j[ok]])
            erwartet[ok] += g[:, None] * rate[j[ok]]
        spektren = self._detektor(erwartet, messzeit, rng)
        if rauschen:
            spektren = rng.poisson(spektren)
        return dict(spektrum=spektren.astype(np.float32), klasse=klasse, durchmesser=d * 10, anteile=anteile,
                    material=material.astype(str), goldschicht=gold * 1e4,       # Schichtdicke in µm
                    messzeit=np.full(n, messzeit), laenge=np.full(n, x[-1] / (n - 1)))

    @staticmethod
    def _detektor(rate, messzeit, rng):
        """Einfallende Raten -> erwartete Zählungen je Kanal: Drift, Pile-up, Totzeit."""
        n = len(rate)
        faktor = 1 + rng.normal(0, DRIFT, n)
        rate = np.array([np.interp(KANAL_E * f, KANAL_E, r) for f, r in zip(faktor, rate)])
        gesamt = rate.sum(1, keepdims=True)
        p = -np.expm1(-gesamt * PULSAUFLOESUNG)         # Anteil der Photonen mit Pile-up
        f = np.fft.rfft(rate, 2 * N_KANAL, axis=1)
        summe = np.clip(np.fft.irfft(f * f, axis=1), 0, None) / gesamt
        schritt = int(round(E0 / DE))                   # Energien addieren sich: E1 + E2
        pile = np.zeros_like(rate)
        pile[:, schritt:] = summe[:, :N_KANAL - schritt]
        return ((1 - p) * rate + p / 2 * pile) * np.exp(-gesamt * TOTZEIT) * messzeit


def datensatz(band, n_laeufe, messzeit, seed, n_pro_lauf=250, rauschen=True):
    """Viele Bandläufe. messzeit: feste Zahl (s) oder (min, max) für zufällige Bandtempi."""
    laeufe = []
    for k, kind in enumerate(np.random.SeedSequence(seed).spawn(n_laeufe)):
        rng = np.random.default_rng(kind)
        t = messzeit if np.isscalar(messzeit) else np.exp(rng.uniform(*np.log(messzeit)))
        lauf = band.lauf(n_pro_lauf, t, rng, rauschen)
        lauf["lauf"] = np.full(n_pro_lauf, k)
        laeufe.append(lauf)
    return {k: np.concatenate([l[k] for l in laeufe]) for k in laeufe[0]}
