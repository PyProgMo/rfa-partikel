"""Zwei Klassifikatoren für dieselben Spektren: 1D-CNN (PyTorch) und Random Forest."""
import numpy as np
import torch
from scipy.special import logsumexp, softmax
from sklearn.ensemble import RandomForestClassifier
from torch import nn

GERAET = "cuda" if torch.cuda.is_available() else "cpu"    # "cuda" gilt auch für AMD/ROCm


def vorbereiten(spektren):
    """Wurzel der Zählungen: Poisson-Rauschen wird damit in allen Kanälen etwa gleich groß."""
    return np.sqrt(spektren).astype(np.float32)


class SpektrenCNN(nn.Module):
    """Kleines 1D-CNN.

    Wichtig: am Ende Flatten statt Global Pooling. Bei Spektren zählt, WO ein Peak liegt
    (das ist das Element). Global Pooling würde genau diese Information wegwerfen.
    """

    def __init__(self, n_klassen):
        super().__init__()
        self.merkmale = nn.Sequential(
            nn.Conv1d(1, 16, 9, padding=4), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(16, 32, 9, padding=4), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(32, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.kopf = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(32 * 32, 64), nn.ReLU(), nn.Linear(64, n_klassen))

    def forward(self, x):                       # x: [Batch, Kanäle]
        return self.kopf(self.merkmale(x[:, None]))


def trainiere_cnn(x, y, x_val, y_val, n_klassen, epochen=15, batch=128, lr=2e-3, seed=0):
    """Trainiert und gibt das Modell der Epoche mit dem kleinsten Validierungsfehler zurück."""
    torch.manual_seed(seed)
    modell = SpektrenCNN(n_klassen).to(GERAET)
    opt = torch.optim.AdamW(modell.parameters(), lr=lr, weight_decay=1e-3)
    schritte = epochen * int(np.ceil(len(x) / batch))
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=schritte)
    verlust = nn.CrossEntropyLoss()
    x, y = torch.from_numpy(vorbereiten(x)), torch.from_numpy(y).long()
    y_v = torch.from_numpy(y_val).long()
    bester, zustand, verlauf = np.inf, None, []
    for epoche in range(epochen):
        modell.train()
        summe = 0.0
        for idx in torch.randperm(len(x)).split(batch):
            opt.zero_grad()
            l = verlust(modell(x[idx].to(GERAET)), y[idx].to(GERAET))
            l.backward()
            opt.step()
            plan.step()
            summe += l.item() * len(idx)
        logits = _logits(modell, x_val)
        val = verlust(logits, y_v).item()
        verlauf.append(dict(epoche=epoche + 1, train=summe / len(x), val=val,
                            val_genauigkeit=(logits.argmax(1) == y_v).float().mean().item()))
        if val < bester:
            bester, zustand = val, {k: v.detach().clone() for k, v in modell.state_dict().items()}
    modell.load_state_dict(zustand)
    return modell, verlauf


@torch.no_grad()
def _logits(modell, spektren, batch=1024):
    modell.eval()
    x = torch.from_numpy(vorbereiten(spektren))
    return torch.cat([modell(b.to(GERAET)).cpu() for b in x.split(batch)])


def cnn_wahrscheinlichkeit(modell, spektren):
    return torch.softmax(_logits(modell, spektren), 1).numpy()


def rf_merkmale(spektren, breite=4):
    """Je 4 Kanäle (80 eV) zusammenfassen: Zählungen, Anteile am Gesamtsignal und Gesamtsignal.

    Diese Variante war auf Validierungsdaten die beste von 18 getesteten (Kanalbreite 4/8/16,
    Zählungen/Anteile/beides, zwei Werte für max_features). So bekommt der Forest eine faire Chance.
    """
    b = spektren.reshape(len(spektren), -1, breite).sum(2)
    gesamt = b.sum(1, keepdims=True)
    return np.concatenate([b, b / np.maximum(gesamt, 1), gesamt], axis=1)


def trainiere_rf(x, y, seed=0, baeume=400):
    rf = RandomForestClassifier(baeume, min_samples_leaf=2, max_features="sqrt", n_jobs=-1, random_state=seed)
    return rf.fit(rf_merkmale(x), y)


def rf_wahrscheinlichkeit(rf, spektren):
    return rf.predict_proba(rf_merkmale(spektren))


def bayes_wahrscheinlichkeit(spektren, vorlagen, vorlagen_klasse, n_klassen, block=500):
    """Näherung der bestmöglichen Klassifikation (Bayes), nur in der Simulation berechenbar.

    vorlagen sind rauschfreie Spektren zufälliger Körner mit derselben Messzeit. Für jedes
    gemessene Spektrum wird die Poisson-Wahrscheinlichkeit unter jeder Vorlage berechnet und
    pro Klasse gemittelt. Mit genug Vorlagen kann kein Modell im Mittel besser sein. Bei großen
    Körnern (viele Zählungen) passen nur wenige Vorlagen, dort ist die Näherung zu niedrig.
    """
    log_v = np.log(np.maximum(vorlagen, 1e-9)).astype(np.float32).T
    summe = vorlagen.sum(1)
    ergebnis = []
    for i in range(0, len(spektren), block):
        ll = spektren[i:i + block] @ log_v - summe
        je_klasse = np.stack([logsumexp(ll[:, vorlagen_klasse == k], axis=1)
                              - np.log((vorlagen_klasse == k).sum()) for k in range(n_klassen)], axis=1)
        ergebnis.append(softmax(je_klasse, axis=1))
    return np.concatenate(ergebnis)
