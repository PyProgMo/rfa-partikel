"""Prüft die Simulation gegen bekannte Physik. Start: python test_physik.py (oder pytest)."""
import numpy as np
import xraydb

import foerderband as fb
import physik as ph

ANLAGE = ph.Roentgenanlage()
REIN = np.eye(len(ph.ELEMENTE))


def test_staerkste_linie_liegt_richtig():
    """Der höchste Peak muss an der Tabellenenergie von Kα bzw. Lα liegen."""
    soll = {"Cu": 8046, "Ta": 8146, "Au": 9713, "Nd": 5228, "Fe": 6405}
    for el, energie in soll.items():
        s = ANLAGE.korn(REIN[[ph.ELEMENTE.index(el)]], np.array([0.05]), np.array([1.0]))[0]
        assert abs(ph.KANAL_E[s.argmax()] - energie) <= 30, el


def test_aufloesung():
    """Ein SDD hat bei Mn Kα (5,9 keV) typisch 125 bis 140 eV Halbwertsbreite."""
    assert 125 < ph.fwhm(5895.0) < 140


def test_antwort_erhaelt_photonen():
    """Ohne Eintrittsverluste darf die Detektorantwort keine Photonen erzeugen."""
    summe = ph.detektorantwort(np.array([5000.0, 8000.0, 12000.0])).sum(1)
    assert (summe < 1).all() and (summe > 0.8).all()


def test_selbstabsorption():
    """Dünn: Signal wächst linear mit der Dicke. Dick: Sättigung."""
    s = ANLAGE.korn(REIN[[0] * 4], np.array([1e-6, 2e-6, 0.5, 1.0]), np.ones(4)).sum(1)
    assert abs(s[1] / s[0] - 2) < 0.01
    assert abs(s[3] / s[2] - 1) < 0.001


def test_kein_signal_unterhalb_der_kante():
    """Photonen unter der Cu-K-Kante (8979 eV) dürfen keine Cu-K-Linien anregen."""
    _, ausbeute = ph.linien_und_anregung("Cu", np.array([8900.0, 9100.0]))
    assert (ausbeute[:, 0] == 0).all() and ausbeute[:, 1].sum() > 0


def test_infodicke_kupfer():
    """Cu Kα kommt nur aus wenigen 10 µm Tiefe: 1/(mu*rho) liegt um 20 µm."""
    tiefe_um = 1e4 / (xraydb.mu_elam("Cu", 8046.0) * 8.96)
    assert 15 < tiefe_um < 30


def test_untergrund_ist_glatt():
    """Das Energieraster der Röhre darf keine künstlichen Wellen im Untergrund erzeugen."""
    s = ANLAGE.band[(ph.KANAL_E > 11_000) & (ph.KANAL_E < 16_000)]
    x = np.arange(len(s))
    glatt = np.polyval(np.polyfit(x, s, 4), x)
    assert abs(s / glatt - 1).max() < 0.02


def test_pileup_und_totzeit():
    """Niedrige Rate: nichts geht verloren. Hohe Rate: weniger Zählungen als Photonen."""
    form = ANLAGE.korn(REIN[[0]], np.array([0.05]), np.array([1.0]))
    rng = np.random.default_rng(0)
    for rate, unten, oben in [(1e3, 0.99, 1.0), (1e6, 0.30, 0.40)]:
        gezaehlt = fb.Foerderband._detektor(form / form.sum() * rate, 1.0, rng).sum()
        assert unten < gezaehlt / rate <= oben, (rate, gezaehlt / rate)


def test_klassen_und_anteile():
    """Massenanteile müssen sich zu 1 addieren."""
    rng = np.random.default_rng(0)
    for k in fb.KLASSEN:
        assert abs(sum(fb.zusammensetzung(k, rng)) - 1) < 1e-9


def test_abstand_aendert_nur_die_lage():
    """Der Abstandsversuch vergleicht dieselben Körner, nur weiter auseinander."""
    eng, weit = (fb.Foerderband(abstand=a).lauf(250, 0.01, np.random.default_rng(0)) for a in (1.5, 10.0))
    assert (eng["klasse"] == weit["klasse"]).all() and (eng["durchmesser"] == weit["durchmesser"]).all()
    assert weit["laenge"][0] > 5 * eng["laenge"][0]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok ", name)
