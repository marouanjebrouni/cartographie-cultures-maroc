"""Trois réseaux de neurones qui lisent la série complète : TempCNN, GRU et Transformer."""
import math

import numpy as np
import torch
from torch import nn

from modeles_ml import poids_parcelles


class TempCNN(nn.Module):
    """Trois couches de convolution 1D : chaque filtre glisse sur le temps et cherche une forme (Pelletier et al., 2019)."""

    def __init__(self, canaux, temps, classes, largeur=64, noyau=5, abandon=0.4):
        super().__init__()
        couches, entree = [], canaux
        for _ in range(3):
            couches += [nn.Conv1d(entree, largeur, noyau, padding=noyau // 2), nn.BatchNorm1d(largeur), nn.ReLU(), nn.Dropout(abandon)]
            entree = largeur
        self.corps = nn.Sequential(*couches)
        self.tete = nn.Sequential(nn.Flatten(), nn.Linear(largeur * temps, 128), nn.BatchNorm1d(128), nn.ReLU(),
                                  nn.Dropout(abandon), nn.Linear(128, classes))

    def forward(self, x):  # x : lot x temps x canaux
        return self.tete(self.corps(x.transpose(1, 2)))


class GRU(nn.Module):
    """Réseau récurrent : il lit la saison date après date et garde une mémoire."""

    def __init__(self, canaux, temps, classes, largeur=64, couches=2, abandon=0.3):
        super().__init__()
        self.gru = nn.GRU(canaux, largeur, couches, batch_first=True, bidirectional=True, dropout=abandon if couches > 1 else 0)
        self.tete = nn.Sequential(nn.LayerNorm(4 * largeur), nn.Dropout(abandon), nn.Linear(4 * largeur, classes))

    def forward(self, x):
        h, _ = self.gru(x)
        return self.tete(torch.cat([h.mean(1), h.max(1).values], 1))


class Transformer(nn.Module):
    """Auto-attention : chaque date peut regarder toutes les autres (Rußwurm et Körner, 2020)."""

    def __init__(self, canaux, temps, classes, largeur=64, couches=2, tetes=4, abandon=0.2):
        super().__init__()
        self.entree = nn.Sequential(nn.LayerNorm(canaux), nn.Linear(canaux, largeur))
        position = torch.arange(temps).unsqueeze(1)
        frequence = torch.exp(torch.arange(0, largeur, 2) * (-math.log(1000.0) / largeur))
        code = torch.zeros(temps, largeur)
        code[:, 0::2], code[:, 1::2] = torch.sin(position * frequence), torch.cos(position * frequence)
        self.register_buffer("position", code)
        bloc = nn.TransformerEncoderLayer(largeur, tetes, 2 * largeur, abandon, batch_first=True, activation="gelu", norm_first=True)
        self.corps = nn.TransformerEncoder(bloc, couches, enable_nested_tensor=False)
        self.tete = nn.Sequential(nn.LayerNorm(largeur), nn.Linear(largeur, classes))

    def forward(self, x):
        return self.tete(self.corps(self.entree(x) + self.position).max(1).values)


RESEAUX = {"TempCNN": TempCNN, "GRU": GRU, "Transformer": Transformer}


def proposer(essai, nom):
    g = dict(poids=essai.suggest_float("poids", 0, 1), pas=essai.suggest_float("pas", 3e-4, 5e-3, log=True),
             decroissance=essai.suggest_float("decroissance", 1e-5, 1e-1, log=True), epoques=essai.suggest_int("epoques", 20, 50, step=10),
             largeur=essai.suggest_categorical("largeur", [32, 64]), abandon=essai.suggest_float("abandon", 0.1, 0.6),
             decalage=essai.suggest_int("decalage", 0, 2), bruit=essai.suggest_float("bruit", 0, 0.2))
    if nom == "TempCNN":
        g["noyau"] = essai.suggest_categorical("noyau", [3, 5, 7])
    else:
        g["couches"] = essai.suggest_int("couches", 1, 2)
    return g


class Reseau:
    """Même usage que les modèles de machine learning : fit, predict, predict_proba."""

    def __init__(self, nom, reglages, graine=0, varier=None):
        self.nom, self.g, self.graine = nom, dict(reglages), graine
        self.varier = varier  # fonction facultative qui modifie chaque lot pendant l'apprentissage (étape 12)

    def fit(self, x, y):
        torch.manual_seed(self.graine)
        rng = np.random.default_rng(self.graine)
        g = dict(self.g)
        force, pas, decroissance = g.pop("poids"), g.pop("pas"), g.pop("decroissance")
        epoques, decalage, bruit = g.pop("epoques"), g.pop("decalage"), g.pop("bruit")
        self.moyenne, self.ecart = x.mean((0, 1)), x.std((0, 1)) + 1e-6  # calculés sur l'apprentissage seulement
        self.noms, rang = np.unique(y, return_inverse=True)
        xt = torch.from_numpy((x - self.moyenne) / self.ecart)
        yt, wt = torch.from_numpy(rang), torch.from_numpy(poids_parcelles(y, force).astype("float32"))
        self.r = RESEAUX[self.nom](x.shape[2], x.shape[1], len(self.noms), **g)
        lot, n = 128, len(y)
        optimiseur = torch.optim.AdamW(self.r.parameters(), lr=pas, weight_decay=decroissance)
        tours = math.ceil(n / lot)
        rythme = torch.optim.lr_scheduler.OneCycleLR(optimiseur, pas, total_steps=epoques * tours, pct_start=0.2)
        self.r.train()
        for _ in range(epoques):
            ordre = torch.from_numpy(rng.permutation(n))
            for i in range(0, n, lot):
                k = ordre[i:i + lot]
                if len(k) < 2:
                    continue
                lx = xt[k]
                if decalage:  # semis un peu plus tôt ou plus tard : on fait glisser la série
                    lx = torch.roll(lx, int(rng.integers(-decalage, decalage + 1)), 1)
                if bruit:
                    lx = lx + bruit * torch.randn_like(lx)
                if self.varier:
                    lx = self.varier(lx, rng)
                perte = (nn.functional.cross_entropy(self.r(lx), yt[k], reduction="none") * wt[k]).mean()
                optimiseur.zero_grad()
                perte.backward()
                nn.utils.clip_grad_norm_(self.r.parameters(), 1.0)
                optimiseur.step()
                rythme.step()
        self.r.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, x):
        xt = torch.from_numpy(((x - self.moyenne) / self.ecart).astype("float32"))
        return torch.cat([torch.softmax(self.r(xt[i:i + 1024]), 1) for i in range(0, len(xt), 1024)]).numpy()

    def predict(self, x):
        return self.noms[self.predict_proba(x).argmax(1)]
