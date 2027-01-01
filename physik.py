"""Physik der Röntgenfluoreszenz: Röhre -> Korn -> Detektor.

Alle Stoffdaten (Absorption, Linienenergien, Fluoreszenzausbeuten) kommen aus der
Datenbank xraydb. Energien in eV, Längen in cm, Massen in g, wenn nicht anders genannt.
"""
import numpy as np
import xraydb
from scipy.special import erf

# --- Annahmen zum Aufbau (hier drehen, um andere Anlagen zu simulieren) -----------------
U_ROEHRE = 40_000            # Röhrenspannung in V. Unter der Nd-K-Kante: Nd nur über L-Linien
ANTEIL_RH_LINIEN = 0.20      # Rh-K-Linien relativ zur Bremsstrahlung (Annahme)
FILTER_AL = 0.01             # 100 µm Aluminium vor der Röhre
LUFTWEG = 2.0                # je 2 cm Luft: Röhre -> Korn und Korn -> Detektor
FENSTER_BE = 12.5e-4         # 12,5 µm Beryllium vor dem Detektor
DICKE_SI = 0.05              # 0,5 mm aktives Silizium
SIN_WINKEL = np.sin(np.radians(45))   # Einfalls- und Ausfallswinkel 45°

ELEKTRONIK_FWHM = 60.0       # Elektronikrauschen in eV
FANO, EPS_SI = 0.115, 3.65   # Fano-Faktor und eV pro Elektron-Loch-Paar in Silizium
ANTEIL_SOCKEL = 0.015        # Anteil unvollständig gesammelter Ladung -> flacher Sockel

E0, DE, N_KANAL = 3000.0, 20.0, 1024          # Spektrum: 3 bis 23,5 keV in 20-eV-Kanälen
KANAL_E = E0 + DE * (np.arange(N_KANAL) + 0.5)

# Neue Elemente immer hinten anfügen. Ab Ni: nur für den Schrottversuch (Stahl, Messing, Lot, Glas, Kunststoff)
ELEMENTE = ["Cu", "Ta", "Au", "Nd", "Fe", "B", "Ni", "Zn", "Sn", "Pb", "Cr", "Ca", "Al", "Si", "O", "C"]
DICHTE_GEBUNDEN = {"O": 3.5, "C": 1.1}       # wirksame Dichte in Glas und Kunststoff, nicht die von Gas oder Graphit
DICHTE = np.array([DICHTE_GEBUNDEN.get(e, xraydb.atomic_density(e)) for e in ELEMENTE])
LUFT = {"N": 0.755, "O": 0.232, "Ar": 0.013}

# Förderbänder: Massenanteile, Dichte (g/cm³), Dicke (cm). Zn und Fe sind Spuren im Kunststoff.
FOLIE = dict(mischung={"C": 0.856, "H": 0.1427, "Zn": 0.001, "Fe": 0.0003}, dichte=1.0, dicke=0.01)
GUMMI = dict(mischung={"C": 0.845, "H": 0.142, "Zn": 0.010, "Fe": 0.003}, dichte=1.1, dicke=0.3)


def mu(mischung, energie, art="total"):
    """Massenschwächungskoeffizient einer Mischung in cm²/g."""
    return sum(w * xraydb.mu_elam(el, energie, kind=art) for el, w in mischung.items())


# --- 1. Röntgenröhre ---------------------------------------------------------------------
def roehrenspektrum():
    """Bremsstrahlung nach Kramers plus Rh-K-Linien, hinter Filter und Luft."""
    e = np.arange(3050.0, U_ROEHRE, 100.0)     # feiner als die Detektorauflösung, sonst Wellen
    n = U_ROEHRE / e - 1
    linien = [l for l in xraydb.xray_lines("Rh", "K").values() if l.intensity > 0.01]
    e_l = np.array([l.energy for l in linien])
    n_l = np.array([l.intensity for l in linien])
    n_l *= ANTEIL_RH_LINIEN * n[e > 5000].sum() / n_l.sum()
    e, n = np.r_[e, e_l], np.r_[n, n_l]
    n = n * np.exp(-xraydb.mu_elam("Al", e) * 2.70 * FILTER_AL - mu(LUFT, e) * 1.2e-3 * LUFTWEG)
    return e, n / n.sum()


# --- 2. Emission eines Elements ------------------------------------------------------------
def linien_und_anregung(element, e_ein):
    """Liefert Linienenergien und je Linie: emittierte Photonen pro (Photon · g/cm²).

    Ablauf: Photoabsorption -> Loch in der K- oder L-Schale -> bei L-Schalen Umverteilung
    durch Coster-Kronig-Übergänge -> Fluoreszenz mit der Ausbeute ω -> Verteilung auf Linien.
    """
    kanten = xraydb.xray_edges(element)
    tau = xraydb.mu_elam(element, e_ein, kind="photo")
    schalen = [s for s in ("K", "L1", "L2", "L3") if s in kanten]
    loch, rest = {}, np.ones_like(e_ein)
    for s in schalen:                                   # von der tiefsten Schale nach außen
        offen = e_ein > kanten[s].energy
        anteil = np.where(offen, 1 - 1 / kanten[s].jump_ratio, 0.0)
        loch[s] = tau * rest * anteil
        rest = rest * (1 - anteil)
    if kanten["L3"].energy > 3000:                      # schwere Elemente: L-Linien sichtbar
        ck = lambda a, b: xraydb.ck_probability(element, a, b, total=True)
        l1, l2 = loch["L1"], loch["L2"]
        loch["L3"] = loch["L3"] + ck("L2", "L3") * l2 + ck("L1", "L3") * l1
        loch["L2"] = l2 + ck("L1", "L2") * l1
    energien, ausbeuten = [], []
    for s in schalen:
        for linie in xraydb.xray_lines(element, s).values():
            if linie.intensity > 0.005 and 3000 < linie.energy < 23000 and loch[s].max() > 0:
                energien.append(linie.energy)
                ausbeuten.append(loch[s] * kanten[s].fyield * linie.intensity)
    return np.array(energien), np.array(ausbeuten).reshape(len(energien), len(e_ein))


def compton(e, winkel=90):
    """Energie nach Compton-Streuung."""
    return e / (1 + e / 510_999 * (1 - np.cos(np.radians(winkel))))


# --- 3. Detektor ---------------------------------------------------------------------------
def fwhm(e):
    """Energieauflösung eines SDD: Elektronikrauschen plus Fano-Statistik."""
    return np.sqrt(ELEKTRONIK_FWHM**2 + 2.355**2 * FANO * EPS_SI * e)


def detektorantwort(e):
    """Matrix [Photonenenergie, Kanal]: Wohin wird ein Photon der Energie e einsortiert?

    Enthält Eintrittsverluste, Gauß-Verbreiterung, Si-Escape-Peak und den flachen Sockel
    aus unvollständig gesammelter Ladung (eine Quelle von Fehlzählungen).
    """
    e = np.atleast_1d(np.asarray(e, float))
    raender = E0 + DE * np.arange(N_KANAL + 1)

    def peak(mitte):
        s = fwhm(np.clip(mitte, 500, None))[:, None] / 2.355
        return np.diff(0.5 * erf((raender[None] - mitte[:, None]) / (np.sqrt(2) * s)), axis=1)

    mu_si, mu_ka = xraydb.mu_elam("Si", e), xraydb.mu_elam("Si", 1740.0)
    escape = 0.5 * 0.92 * 0.043 * (1 - mu_ka / mu_si * np.log(1 + mu_si / mu_ka))
    sockel = np.clip((e[:, None] - raender[None, :-1]) / DE, 0, 1) * (DE / e[:, None])
    matrix = ((1 - escape - ANTEIL_SOCKEL)[:, None] * peak(e)
              + escape[:, None] * peak(e - 1740) + ANTEIL_SOCKEL * sockel)
    eintritt = np.exp(-xraydb.mu_elam("Be", e) * 1.85 * FENSTER_BE - mu(LUFT, e) * 1.2e-3 * LUFTWEG)
    absorbiert = 1 - np.exp(-mu_si * 2.33 * DICKE_SI)
    return (eintritt * absorbiert)[:, None] * matrix


# --- 4. Spektrum eines Korns ---------------------------------------------------------------
class Roentgenanlage:
    """Berechnet erwartete Spektren (ohne Zählrauschen) für viele Körner auf einmal."""

    def __init__(self, band=FOLIE):
        self.e_ein, self.n_ein = roehrenspektrum()
        self.e_inc = compton(self.e_ein)
        self.r_coh, self.r_inc = detektorantwort(self.e_ein), detektorantwort(self.e_inc)
        tabelle = lambda e, art="total": np.array([xraydb.mu_elam(x, e, kind=art) for x in ELEMENTE])
        self.mu_ein, self.mu_inc = tabelle(self.e_ein), tabelle(self.e_inc)
        self.s_coh, self.s_inc = tabelle(self.e_ein, "coh"), tabelle(self.e_ein, "incoh")
        self.linien = []
        for i, el in enumerate(ELEMENTE):
            e_l, ausbeute = linien_und_anregung(el, self.e_ein)
            if len(e_l):
                self.linien.append((i, e_l, ausbeute, tabelle(e_l), detektorantwort(e_l)))
        self.band = self._band(**band)

    @staticmethod
    def _tiefe(chi, massenbelegung):
        """Integral von exp(-chi·m) über die Dicke: Selbstabsorption hinein und hinaus."""
        return -np.expm1(-chi * massenbelegung) / chi

    @staticmethod
    def _belegung(anteile, dicke):
        """Masse pro Fläche in g/cm² als Spalte [n, 1]."""
        return ((1 / (anteile / DICHTE).sum(1)) * dicke)[:, None]

    def korn(self, anteile, dicke, flaeche, schicht=None):
        """Erwartetes Spektrum je Korn [n, Kanal].

        anteile: Massenanteile [n, Element]; dicke: mittlere Dicke in cm; flaeche: in cm².
        schicht: (anteile, dicke) einer Deckschicht je Korn, zum Beispiel Gold auf Kupfer.
        Näherung: Jedes Korn ist eine Platte (Sherman-Gleichung, nur Primäranregung). Die Schicht
        liegt nur auf der Seite von Röhre und Detektor.
        """
        belegung = self._belegung(anteile, dicke)
        if schicht is None:
            return self._lage(anteile, belegung) * flaeche[:, None]
        deckel = (schicht[0], self._belegung(*schicht))
        return (self._lage(*deckel) + self._lage(anteile, belegung, deckel)) * flaeche[:, None]

    def _lage(self, anteile, belegung, deckel=None):
        """Spektrum einer Lage pro cm². deckel: (anteile, belegung) einer Schicht, die darüber liegt."""
        mu_rein = anteile @ self.mu_ein

        def durch_deckel(mu_raus, j=slice(None)):
            """Schwächung in der Deckschicht auf dem Weg hinein und hinaus."""
            if deckel is None:
                return 1.0
            a, m = deckel[0][j], deckel[1][j]
            return np.exp(-(a @ self.mu_ein + a @ mu_raus) * m / SIN_WINKEL)

        spektrum = np.zeros((len(anteile), N_KANAL))
        for i, e_l, ausbeute, mu_l, antwort in self.linien:
            j = np.flatnonzero(anteile[:, i])               # nur Körner, die das Element enthalten
            if not len(j):
                continue
            mu_raus = anteile[j] @ mu_l
            intensitaet = np.stack([
                (self._tiefe((mu_rein[j] + mu_raus[:, [k]]) / SIN_WINKEL, belegung[j])
                 * durch_deckel(mu_l[:, [k]], j) * self.n_ein * ausbeute[k]).sum(1)
                for k in range(len(e_l))], axis=1)
            spektrum[j] += (anteile[j][:, [i]] * intensitaet) @ antwort
        t_coh = self._tiefe(2 * mu_rein / SIN_WINKEL, belegung) * durch_deckel(self.mu_ein)
        t_inc = self._tiefe((mu_rein + anteile @ self.mu_inc) / SIN_WINKEL, belegung) * durch_deckel(self.mu_inc)
        spektrum += (t_coh * (anteile @ self.s_coh) * self.n_ein) @ self.r_coh
        spektrum += (t_inc * (anteile @ self.s_inc) * self.n_ein) @ self.r_inc
        return spektrum

    def _band(self, mischung, dichte, dicke):
        """Untergrund des Förderbands pro cm²: Streuung plus Zn- und Fe-Spuren."""
        belegung = dichte * dicke
        mu_rein = mu(mischung, self.e_ein)
        t_coh = self._tiefe(2 * mu_rein / SIN_WINKEL, belegung)
        t_inc = self._tiefe((mu_rein + mu(mischung, self.e_inc)) / SIN_WINKEL, belegung)
        s = (t_coh * mu(mischung, self.e_ein, "coh") * self.n_ein) @ self.r_coh
        s += (t_inc * mu(mischung, self.e_ein, "incoh") * self.n_ein) @ self.r_inc
        for el in ("Zn", "Fe"):
            e_l, ausbeute = linien_und_anregung(el, self.e_ein)
            chi = (mu_rein[None] + mu(mischung, e_l)[:, None]) / SIN_WINKEL
            intensitaet = (self._tiefe(chi, belegung) * self.n_ein * ausbeute).sum(1)
            s += mischung[el] * intensitaet @ detektorantwort(e_l)
        return s
